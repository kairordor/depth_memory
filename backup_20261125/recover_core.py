#!/usr/bin/env python3
"""Resume unchanged core training, with safer runtime and visible evaluation progress."""
import sys
import depth_memory_experiment as e
from runtime_support import install
if __name__=='__main__':
 install()
 sys.argv=[sys.argv[0],'--run','--suite','core','--resume','--retry-failed','--workers','0',*sys.argv[1:]]
 e.main()
