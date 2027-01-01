"""Re-run validation of the saved trained model and baseline, without re-training."""
from astrolearn import set_seed,re_evaluate
if __name__=='__main__':
    set_seed()
    re_evaluate()
