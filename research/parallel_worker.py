"""Run the frozen training implementation with safe shared-cache preparation."""
import os
os.environ.setdefault('QLIB_ROLLING_CACHE','/root/qlib_rolling_cache')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','2')
import sys
from filelock import FileLock
import train

def main():
    # Retain frozen train.py/config signatures and all model/optimizer settings.
    # Serialise cache creation only; release before fitting independent models.
    lock=FileLock(str(train.CACHE/'parallel_preparation.lock'))
    original_neural,original_trees=train.neural,train.trees
    def neural(*args,**kwargs):
        lock.release()
        train.torch.set_num_threads(2)
        return original_neural(*args,**kwargs)
    def trees(*args,**kwargs):
        lock.release()
        return original_trees(*args,**kwargs)
    train.neural,train.trees=neural,trees
    lock.acquire()
    try:train.main()
    finally:
        if lock.is_locked:lock.release()

if __name__=='__main__':main()
