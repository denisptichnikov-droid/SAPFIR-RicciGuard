from pathlib import Path
import sys
import evaluate
from shutil import copyfile
tag,part,parts=sys.argv[1:]
copyfile(Path('ranks')/(tag+'.json'),Path('ranks')/'ours-0.json')
evaluate.GROUPS['ours']=['ours']
evaluate.GENERATE.add('ours')
evaluate.run('ours',int(part),int(parts))
