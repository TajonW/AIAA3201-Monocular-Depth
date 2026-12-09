"""RGB-tracked vehicle display-value diagnostics from existing predictions."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
START, STOP = 6, 17
# Vehicle/passenger polygon selected from RGB frame 6 only, before inspecting depth.
POLYGON = [[130,90],[194,90],[210,109],[217,88],[275,92],[290,112],
           [287,128],[221,128],[211,120],[145,134],[134,117]]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def csv_file(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="vehicle_track_06_17")
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        parser.error("Use a single-directory run name")
    out = ROOT / "outputs/analysis" / args.run_name
    if out.exists():
        parser.error("Output exists; choose a fresh run name")
    out.mkdir(parents=True)
    source = ROOT / "outputs/video/rollercoaster_70_518/input_rgb.npz"
    rgb = np.load(source)["frames"]
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in rgb]
    green = [cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_RGB2HSV),
                        np.array([25,45,30], np.uint8), np.array([95,255,255], np.uint8)) for frame in rgb]
    mask = np.zeros(gray[START].shape, np.uint8)
    cv2.fillPoly(mask, [np.array(POLYGON, np.int32)], 255)
    mask = cv2.erode(mask, np.ones((3,3), np.uint8))
    seeds = cv2.goodFeaturesToTrack(gray[START], maxCorners=24, qualityLevel=.03,
                                  minDistance=5, mask=mask, blockSize=3)
    if seeds is None:
        raise RuntimeError("No RGB feature seeds")
    points = seeds.copy()
    valid = np.ones(len(seeds), bool)
    positions, validity = [points[:,0].copy()], [valid.copy()]
    fb_errors, patch_errors = [np.zeros(len(seeds))], [np.zeros(len(seeds))]
    supports = [np.full(len(seeds), np.nan)]
    options = dict(winSize=(15,15), maxLevel=2,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,30,.01))
    for i in range(START, STOP):
        nxt, status, error = cv2.calcOpticalFlowPyrLK(gray[i], gray[i+1], points, None, **options)
        back, reverse_status, _ = cv2.calcOpticalFlowPyrLK(gray[i+1], gray[i], nxt, None, **options)
        fb = np.linalg.norm(back[:,0] - points[:,0], axis=1)
        support = np.array([cv2.getRectSubPix(green[i+1],(9,9),tuple(map(float,xy))).mean()/255
                            for xy in nxt[:,0]])
        valid &= ((status[:,0] == 1) & (reverse_status[:,0] == 1) & (fb < 1.)
                  & (error[:,0] < 20.) & (support >= .1)
                  & (nxt[:,0,0] > 8) & (nxt[:,0,0] < 632)
                  & (nxt[:,0,1] > 8) & (nxt[:,0,1] < 352))
        points = nxt
        positions.append(points[:,0].copy()); validity.append(valid.copy())
        fb_errors.append(fb.copy()); patch_errors.append(error[:,0].copy()); supports.append(support)
    positions, validity = np.array(positions), np.array(validity)
    fb_errors, patch_errors, supports = map(np.array,(fb_errors,patch_errors,supports))
    # Analyze precisely the requested 12-frame interval; never shorten it to retain tracks.
    last = STOP - START
    ids = np.flatnonzero(validity[last])
    frames = np.arange(START, STOP + 1)
    if len(ids) == 0:
        raise RuntimeError("No complete RGB tracks across the requested frame 6-17 interval")
    rgb_rows = []
    for j, index in enumerate(range(START,STOP+1)):
        for feature in range(len(seeds)):
            rgb_rows.append(dict(feature_id=feature, frame_index=index, x=float(positions[j,feature,0]),
                                 y=float(positions[j,feature,1]), valid_prefix=bool(validity[j,feature]),
                                 fb_px=float(fb_errors[j,feature]), patch_error=float(patch_errors[j,feature]),
                                 green_patch_fraction=None if j==0 else float(supports[j,feature])))
    csv_file(out / "rgb_tracking_audit.csv", rgb_rows)
    roots = [ROOT / "outputs/framewise/rollercoaster_70", ROOT / "outputs/video/rollercoaster_70_518"]
    norms = [json.loads((p/"normalization.json").read_text()) for p in roots]
    vda_file = roots[1] / "depths.npz"
    vda = np.load(vda_file)["depths"]
    values = np.empty((2,len(ids),len(frames)),np.float64)
    hashes = {str(source.relative_to(ROOT)):sha(source), str(vda_file.relative_to(ROOT)):sha(vda_file)}
    for p in roots:
        hashes[str((p/"normalization.json").relative_to(ROOT))] = sha(p/"normalization.json")
    for j,index in enumerate(frames):
        path = roots[0]/"frames"/f"{index:06d}"/"relative_depth.npy"
        da = cv2.resize(np.load(path),(640,360),interpolation=cv2.INTER_LINEAR)
        hashes[str(path.relative_to(ROOT))] = sha(path)
        for model,raw in enumerate((da,vda[index])):
            normalized = (raw-norms[model]["minimum"])/(norms[model]["maximum"]-norms[model]["minimum"])
            for k,feature in enumerate(ids):
                xy=tuple(map(float,positions[j,feature]))
                values[model,k,j] = float(cv2.getRectSubPix(normalized,(1,1),xy)[0,0])
    assert np.isfinite(values).all()
    sample_rows, metric_rows = [], []
    for k,feature in enumerate(ids):
        for j,index in enumerate(frames):
            sample_rows.append(dict(feature_id=int(feature),frame_index=int(index),
                                    x=float(positions[j,feature,0]),y=float(positions[j,feature,1]),
                                    da_display_value=float(values[0,k,j]),vda_display_value=float(values[1,k,j])))
        for model,name in enumerate(("DA V2-Small","VDA-Small")):
            seq=values[model,k]
            metric_rows.append(dict(feature_id=int(feature),model=name,start_frame=START,end_frame=int(frames[-1]),
                                    frame_count=len(frames),display_range=float(np.ptp(seq)),
                                    median_abs_step=float(np.median(np.abs(np.diff(seq)))),
                                    mean_abs_step=float(np.mean(np.abs(np.diff(seq)))),
                                    max_fb_px=float(fb_errors[:last+1,feature].max()),
                                    max_patch_error=float(patch_errors[:last+1,feature].max())))
    csv_file(out/"samples.csv",sample_rows);csv_file(out/"per_track_metrics.csv",metric_rows)
    aggregates={name:{key:float(np.median([r[key] for r in metric_rows if r["model"]==name]))
                      for key in ("display_range","median_abs_step","mean_abs_step")}
                for name in ("DA V2-Small","VDA-Small")}
    counts={key:int(sum(metric_rows[2*k+1][key] < metric_rows[2*k][key] for k in range(len(ids))))
            for key in ("display_range","median_abs_step","mean_abs_step")}
    summary=dict(source_frames=[START,STOP],candidate_count=len(seeds),
                 surviving_prefix_counts=[dict(frame=START+j,count=int(v.sum())) for j,v in enumerate(validity)],
                 full_window_complete_tracks=int(validity[-1].sum()),analyzed_frames=[START,int(frames[-1])],
                 analyzed_frame_count=len(frames),analyzed_track_count=len(ids),feature_ids=ids.tolist(),
                 selection="All RGB tracks passing the unchanged checks over the entire requested 6-17 interval; no shortened interval or depth-based selection",
                 aggregates="Median across all retained tracks of each track-level statistic",
                 metrics=aggregates,vda_smaller_track_counts=counts,
                 max_fb_px=float(fb_errors[:last+1,ids].max()),
                 median_fb_px=float(np.median(fb_errors[1:last+1,ids])),
                 max_patch_error=float(patch_errors[:last+1,ids].max()),
                 units="Fraction of each method's unchanged original full-clip display range; not meters",
                 limitations="Small RGB feature sample on one moving vehicle, only tracks surviving the requested interval; arbitrary relative outputs and real motion/depth changes; not GT flicker error, accuracy, significance test, or temporal-module ablation")
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    # Show every retained point; no favorable-example selection.
    nrows = 1 + int(np.ceil(len(ids)/3))
    figure,axes=plt.subplots(nrows,3,figsize=(15,3.5*nrows),squeeze=False)
    colors=plt.get_cmap("tab10")
    for ax,index in zip(axes[0],(START,START+last//2,int(frames[-1]))):
        ax.imshow(rgb[index][65:165,110:330])
        for k,feature in enumerate(ids):
            xy=positions[index-START,feature]-[110,65]
            ax.plot(xy[0],xy[1],"+",color=colors(k),markersize=13,markeredgewidth=2)
            ax.annotate(str(feature),(xy[0]+2,xy[1]-2),color=colors(k),fontsize=9)
        ax.set_title(f"RGB tracks | source frame {index}");ax.axis("off")
    for k,(ax,feature) in enumerate(zip(axes[1:].ravel(),ids)):
        for model,name in enumerate(("DA V2-Small","VDA-Small")):
            ax.plot(frames,values[model,k],"o-",label=name,markersize=4)
        ax.set_title(f"Feature {feature} | both fixed full-clip ranges")
        ax.set_xlabel("Source frame");ax.set_ylabel("Normalized display value")
        ax.grid(alpha=.25);ax.legend(fontsize=8)
    for ax in axes[1:].ravel()[len(ids):]:
        ax.axis("off")
    figure.suptitle("Vehicle case: all retained RGB tracks (descriptive, not GT temporal error)",fontsize=14)
    figure.tight_layout(rect=(0,0,1,.95));figure.savefig(out/"diagnostic.png",dpi=145);plt.close(figure)
    manifest=dict(script_sha256=sha(Path(__file__)),input_sha256=hashes,
                  rgb_tracking=dict(polygon_xy=POLYGON,erosion=3,max_corners=24,quality_level=.03,
                                    min_distance=5,corner_block_size=3,lk_window=[15,15],lk_max_level=2,
                                    fb_limit_px=1.,patch_error_limit=20.,green_hsv_bounds=[[25,45,30],[95,255,255]],
                                    green_support_patch=[9,9],minimum_green_fraction=.1,
                                    no_reseeding=True,invalid_tracks_never_reenter=True),
                  normalization=norms,depth_sampling="DA scalar resize INTER_LINEAR to 640x360; bilinear subpixel point sampling for both",
                  display_range="max(u)-min(u) for each track",median_abs_step="median(abs(u[t+1]-u[t])) for each track",
                  inference_performed=False,raw_predictions_modified=False,opencv=cv2.__version__,numpy=np.__version__)
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    assert all(sha(ROOT/name)==value for name,value in hashes.items())
    tables=ROOT/"results/tables/video_analysis";figures=ROOT/"results/figures/video_analysis"
    for p in (tables,figures):p.mkdir(parents=True,exist_ok=True)
    exports = [tables/f"{args.run_name}_{name}" for name in
               ("summary.json","samples.csv","per_track_metrics.csv","rgb_tracking_audit.csv","manifest.json")]
    exports.append(figures/f"{args.run_name}.png")
    if any(p.exists() for p in exports):
        raise FileExistsError("An exported result already exists; preserve it and use a new run name")
    for name in ("summary.json","samples.csv","per_track_metrics.csv","rgb_tracking_audit.csv","manifest.json"):
        shutil.copy2(out/name,tables/f"{args.run_name}_{name}")
    shutil.copy2(out/"diagnostic.png",figures/f"{args.run_name}.png")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":main()
