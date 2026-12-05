"""Upload original.csv to Adaption and run adapt; record honest outcome."""
import os, subprocess, json, pathlib, time
os.environ.update(http_proxy="http://127.0.0.1:8888", https_proxy="http://127.0.0.1:8888")
for k in ["HTTP_PROXY","HTTPS_PROXY","ALL_PROXY","all_proxy","NO_PROXY","no_proxy"]: os.environ.pop(k,None)
raw = subprocess.check_output(["python3", os.path.expanduser("~/workspace/custom-connectors/custom.doppler/bin/doppler.py"),
 "get","--project","muse","--config","dev","ADAPTION_API_KEY"], text=True).strip()
key = json.loads(raw)["value"]["raw"]
from adaption import Adaption
import httpx
client = Adaption(api_key=key, http_client=httpx.Client(proxy="http://127.0.0.1:8888", verify=False, timeout=120))
out = {"attempted": True}
try:
    up = client.datasets.upload_file("data/original.csv", name="school-support-tickets-original")
    out["upload"] = up.model_dump() if hasattr(up,"model_dump") else str(up)
    ds_id = out["upload"].get("dataset_id") or out["upload"].get("id")
    out["dataset_id"] = ds_id
    print("dataset_id", ds_id, flush=True)
    mapping = {"prompt":"text","completion":"label"}
    est = client.datasets.adapt(ds_id, column_mapping=mapping, estimate=True)
    out["estimate"] = est.model_dump() if hasattr(est,"model_dump") else str(est)
    print("estimate", json.dumps(out["estimate"], default=str)[:500], flush=True)
    run = client.datasets.adapt(ds_id, column_mapping=mapping)
    out["adapt"] = run.model_dump() if hasattr(run,"model_dump") else str(run)
    print("adapt", json.dumps(out["adapt"], default=str)[:500], flush=True)
    status = client.datasets.wait_for_completion(ds_id, timeout=480)
    out["status"] = status.model_dump() if hasattr(status,"model_dump") else str(status)
    print("status", json.dumps(out["status"], default=str)[:500], flush=True)
    dl = client.datasets.download(ds_id, file_format="csv")
    pathlib.Path("data/adaption_adapted.csv").write_bytes(dl.read())
    out["downloaded_bytes"] = pathlib.Path("data/adaption_adapted.csv").stat().st_size
except Exception as e:
    import traceback; out["error"]=(f"{type(e).__name__}: {e} cause={e.__cause__!r}")[:800]
    print("ERROR", out["error"], flush=True)
pathlib.Path("adaption_run.json").write_text(json.dumps(out, indent=2, default=str))
