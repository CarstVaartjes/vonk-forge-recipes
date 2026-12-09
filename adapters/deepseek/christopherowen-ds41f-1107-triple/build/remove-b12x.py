import glob
import shutil
import sysconfig

pure = sysconfig.get_paths()["purelib"]
for pattern in ("b12x*", "flashinfer/experimental/b12x*"):
    for entry in glob.glob(f"{pure}/{pattern}"):
        shutil.rmtree(entry, ignore_errors=True)
