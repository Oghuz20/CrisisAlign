import argparse
import json

from crisisalign.inference import CrisisAlign

parser = argparse.ArgumentParser()
parser.add_argument("--bundle", required=True)
parser.add_argument("--text")
parser.add_argument("--image")
parser.add_argument("--device", default="cpu")
args = parser.parse_args()
model = CrisisAlign(args.bundle, device=args.device)
print(json.dumps(model.predict(args.text, args.image), indent=2))
