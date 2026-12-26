// parallel small-row reader: 48 persistent threads, buffered pread (page cache = reclaimable)
// Supports both read_rows() and read_rows_pair() (weight row + per-row scale in one pool wake-up).
#define _GNU_SOURCE
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <unistd.h>
#define NT 48
static pthread_mutex_t mu=PTHREAD_MUTEX_INITIALIZER, call=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t go=PTHREAD_COND_INITIALIZER, fin=PTHREAD_COND_INITIALIZER;
static const int *fds; static const int64_t *offs, *soffs; static int64_t n; static int rb, sb;
static uint8_t *out, *sout;
static atomic_llong nxt; static atomic_int bad; static int active=0, started=0; static uint64_t gen=0;

static void work(void){
    int64_t i;
    while((i=atomic_fetch_add(&nxt,8))<n){
        int64_t e=i+8<n?i+8:n;
        for(;i<e;i++){
            if(pread(fds[i],out+i*rb,rb,offs[i])!=rb) atomic_store(&bad,1);
            if(sout && pread(fds[i],sout+i*sb,sb,soffs[i])!=sb) atomic_store(&bad,1);
        }
    }
}
static void *loop(void*a){
    uint64_t seen=0;
    pthread_mutex_lock(&mu);
    for(;;){
        while(gen==seen) pthread_cond_wait(&go,&mu);
        seen=gen;
        pthread_mutex_unlock(&mu);
        work();
        pthread_mutex_lock(&mu);
        if(--active==0) pthread_cond_signal(&fin);
    }
}
static int dispatch(const int *f,const int64_t *o,const int64_t *so,int64_t cnt,int row_bytes,int scale_bytes,uint8_t *dst,uint8_t *sdst){
    pthread_mutex_lock(&call); pthread_mutex_lock(&mu);
    if(!started){
        for(int i=0;i<NT;i++){
            pthread_t t;
            if(pthread_create(&t,0,loop,0)){pthread_mutex_unlock(&mu);pthread_mutex_unlock(&call);return 2;}
            pthread_detach(t);
        }
        started=1;
    }
    fds=f; offs=o; soffs=so; n=cnt; rb=row_bytes; sb=scale_bytes; out=dst; sout=sdst;
    atomic_store(&nxt,0); atomic_store(&bad,0); active=NT; gen++;
    pthread_cond_broadcast(&go);
    while(active) pthread_cond_wait(&fin,&mu);
    int r=atomic_load(&bad);
    pthread_mutex_unlock(&mu); pthread_mutex_unlock(&call);
    return r;
}
int read_rows(const int *f,const int64_t *o,int64_t cnt,int row_bytes,uint8_t *dst){
    return dispatch(f,o,0,cnt,row_bytes,0,dst,0);
}
int read_rows_pair(const int *f,const int64_t *o,const int64_t *so,int64_t cnt,int row_bytes,int scale_bytes,uint8_t *dst,uint8_t *sdst){
    return dispatch(f,o,so,cnt,row_bytes,scale_bytes,dst,sdst);
}
