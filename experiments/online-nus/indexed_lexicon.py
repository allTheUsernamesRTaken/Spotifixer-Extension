"""Experimental CLI compatibility entrypoint for the tested local FST index."""
from pathlib import Path
import runpy
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from local_sync.fst_index import MAGIC,IndexedLexicon,build_index,header

if __name__=='__main__':runpy.run_module('local_sync.fst_index',run_name='__main__')
