"""Training-length check after the learning-rate selection (TA feedback: tune each method properly).

For every method: val arrival (path-only route, seed 0) at its selected learning rate with the
standard 500 epochs (outputs/spatial_lr_selection.json prefix) vs EPOCHS_LONG epochs (prefix + _e2000).
Keeps the better one; ties go to 500. Writes outputs/spatial_final_selection.json:
{short: {"lr", "epochs", "prefix", "lr_original", "val_500", "val_long"}}. Refuses while results are missing.

Usage: python select_epochs.py
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from select_lr import arrival, E

EPOCHS_LONG = 2000
sel = json.load(open("/w/20262/mnonna/outputs/spatial_lr_selection.json"))
out, missing = {}, []
for short, s in sel.items():
    f500 = os.path.join(E, f"{s['prefix']}_s0_val_spatial.json")
    flong = os.path.join(E, f"{s['prefix']}_e{EPOCHS_LONG}_s0_val_spatial.json")
    if not os.path.exists(flong):
        missing.append(flong); continue
    v500, vlong = arrival(f500), arrival(flong)
    long_ = vlong > v500
    out[short] = {"lr": s["lr"], "lr_original": s["lr_original"], "epochs": EPOCHS_LONG if long_ else 500,
                  "prefix": f"{s['prefix']}_e{EPOCHS_LONG}" if long_ else s["prefix"],
                  "val_500": round(v500, 2), "val_long": round(vlong, 2)}
    print(f"{short:36s} lr {s['lr']:g}: 500 ep {v500:5.1f}  {EPOCHS_LONG} ep {vlong:5.1f}  -> {out[short]['epochs']}")
if missing:
    raise SystemExit("missing val results:\n  " + "\n  ".join(missing))
json.dump(out, open("/w/20262/mnonna/outputs/spatial_final_selection.json", "w"), indent=1)
print("wrote /w/20262/mnonna/outputs/spatial_final_selection.json")
