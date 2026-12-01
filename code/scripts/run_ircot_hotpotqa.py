"""Run the author-aligned IRCoT algorithm; see run_ircot_reference_eval."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_ircot_reference_eval import main
if __name__ == '__main__':
    raise SystemExit(main(default_dataset='hotpotqa'))
