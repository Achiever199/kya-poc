"""Train the PoC models on the TOY synthetic dataset and save them. Prints sizes only (no metrics)."""
import collections, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kya.generator import ISSUER_PUBKEYS, make_dataset
from kya.models import save, train

principals, data = make_dataset(seed=0)
by_actor = collections.Counter(l["actor"] for _, l in data)
print(f"sessions: {len(data)}  by actor: {dict(by_actor)}  malicious: {sum(l['malicious'] for _, l in data)}")
models = train(data, principals, ISSUER_PUBKEYS, seed=0)
os.makedirs("models", exist_ok=True)
save(models, "models/poc_models.pkl")
print("saved models/poc_models.pkl  (toy data: no performance is claimed)")
