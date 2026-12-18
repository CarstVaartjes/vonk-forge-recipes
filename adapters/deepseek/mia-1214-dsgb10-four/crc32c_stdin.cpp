// CRC32C matching dsgb10 dsw::crc32c (ARMv8 CRC, init 0 -> invert).
#include <arm_acle.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unistd.h>

__attribute__((target("+crc"))) static uint32_t crc32c(const void* data, size_t n, uint32_t crc = 0) {
  auto* p = static_cast<const uint8_t*>(data);
  crc = ~crc;
  while (n && (reinterpret_cast<uintptr_t>(p) & 7)) {
    crc = __crc32cb(crc, *p++);
    n--;
  }
  while (n >= 32) {
    uint64_t v[4];
    std::memcpy(v, p, 32);
    crc = __crc32cd(crc, v[0]);
    crc = __crc32cd(crc, v[1]);
    crc = __crc32cd(crc, v[2]);
    crc = __crc32cd(crc, v[3]);
    p += 32;
    n -= 32;
  }
  while (n >= 8) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    crc = __crc32cd(crc, v);
    p += 8;
    n -= 8;
  }
  while (n--) crc = __crc32cb(crc, *p++);
  return ~crc;
}

int main() {
  uint8_t buf[1 << 20];
  uint32_t c = 0;
  ssize_t n;
  while ((n = read(0, buf, sizeof buf)) > 0) c = crc32c(buf, static_cast<size_t>(n), c);
  if (n < 0) return 1;
  std::printf("%08x\n", c);
  return 0;
}
