"""RGB-verified revealed-sky residual diagnostic; NOT ground-truth ghosting error."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASES = {'06_17': (6, 17, (110, 65, 330, 165)),
         '28_44': (28, 44, (130, 55, 330, 205))}
MODELS = ('DA V2-Small', 'VDA-Small')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def rgb_masks(rgb, box):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    sky = (h >= 95) & (h <= 120) & (s >= 50) & (v >= 80)
    green = (h >= 25) & (h <= 95) & (s >= 45) & (v >= 30)
    roi = np.zeros(sky.shape, bool)
    x1, y1, x2, y2 = box; roi[y1:y2, x1:x2] = True
    green &= roi
    near_green = cv2.dilate(green.astype('uint8'), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))) > 0
    # Vehicle-neighborhood support, not a semantic segmentation or a depth GT mask.
    foreground = (~sky) & near_green & roi
    return sky & roi, foreground, green, roi


def matched_control(current_sky, prior_skies, distance, revealed):
    persistent = current_sky & np.logical_and.reduce(prior_skies)
    persistent &= ~revealed
    # Match current-foreground distance in 1-pixel bins; weights use the SAME mask for both methods.
    bins = np.minimum(np.floor(distance).astype(int), 20)
    selected = np.zeros_like(revealed); weights = np.zeros(revealed.shape, np.float64)
    for b in np.unique(bins[revealed]):
        r = revealed & (bins == b)
        c = persistent & (bins == b)
        if c.sum() >= 5:
            selected |= r
            weights[c] = r.sum() / c.sum()
    return selected, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', default='vehicle_ghosting_rgb_v1')
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name: parser.error('Use a single-directory run name')
    out = ROOT/'outputs/analysis'/args.run_name
    if out.exists(): parser.error('Use a fresh run name; existing outputs are preserved')
    exports = [ROOT/'results/tables/video_analysis'/f'{args.run_name}_{s}' for s in ('frames.csv','summary.json','manifest.json')]
    figure_path = ROOT/'results/figures/video_analysis'/f'{args.run_name}.png'
    audit_path = ROOT/'results/figures/video_analysis'/f'{args.run_name}_masks.png'
    if any(p.exists() for p in exports+[figure_path,audit_path]): parser.error('An export already exists')
    out.mkdir(parents=True)
    old_files = list((ROOT/'results').rglob('vehicle*'))
    protected = {str(p.relative_to(ROOT)):sha(p) for p in old_files if p.is_file()}
    da_root = ROOT/'outputs/framewise/rollercoaster_70'
    vd_root = ROOT/'outputs/video/rollercoaster_70_518'
    source = vd_root/'input_rgb.npz'
    rgb = np.load(source,allow_pickle=False)['frames']
    vda_file = vd_root/'depths.npz'
    vda = np.load(vda_file,allow_pickle=False)['depths']
    norms = [json.loads((p/'normalization.json').read_text()) for p in (da_root,vd_root)]
    inputs = {str(p.relative_to(ROOT)):sha(p) for p in (source,vda_file,da_root/'normalization.json',vd_root/'normalization.json')}
    data = {}
    for a,b,_ in CASES.values():
        for i in range(a,b+1):
            p = da_root/f'frames/{i:06d}/relative_depth.npy'
            inputs[str(p.relative_to(ROOT))] = sha(p)
            da = cv2.resize(np.load(p,allow_pickle=False),(640,360),interpolation=cv2.INTER_LINEAR)
            data[i] = [(raw-n['minimum'])/(n['maximum']-n['minimum']) for raw,n in zip((da,vda[i]),norms)]
    rows, archived, snapshots = [], {}, []
    for case,(a,b,box) in CASES.items():
        masks = {i:rgb_masks(rgb[i],box) for i in range(a,b+1)}
        for erosion in (0,1):
            erode = lambda m: cv2.erode(m.astype('uint8'),np.ones((3,3),np.uint8)).astype(bool) if erosion else m
            for k in (1,3,5):
                for i in range(a+k,b+1):
                    sky, fg, green, roi = masks[i]
                    current_sky = erode(sky)
                    old_fg = erode(masks[i-k][1])
                    candidate = current_sky & old_fg
                    distance = cv2.distanceTransform((~fg).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
                    candidate &= distance <= 15
                    persistent = [erode(masks[j][0]) for j in range(i-k,i)]
                    revealed, weights = matched_control(current_sky,persistent,distance,candidate)
                    n = int(revealed.sum())
                    if n < 10: continue
                    # Sky baseline away from current vehicle; same spatial support for both methods.
                    base_sky = current_sky & (distance >= 10)
                    if base_sky.sum() < 20 or green.sum() < 20: continue
                    for m,name in enumerate(MODELS):
                        u = data[i][m]
                        baseline = float(np.median(u[base_sky]))
                        contrast = float(np.median(u[green])-baseline)
                        if contrast <= .05:
                            raise RuntimeError('Insufficient vehicle/sky contrast; collapsed output cannot earn a low score')
                        residual = np.maximum((u-baseline)/contrast,0)  # no upper clipping
                        rv = float(residual[revealed].mean())
                        rc = float(np.sum(residual*weights)/weights.sum())
                        row = dict(case=case,erosion_px=erosion,history_frames=k,frame=i,
                                   revealed_px=n,candidate_px=int(candidate.sum()),control_px=int((weights>0).sum()),
                                   sky_baseline=baseline,vehicle_sky_contrast=contrast,
                                   revealed_residual=rv,matched_control_residual=rc,excess_residual=rv-rc)
                        for threshold in (.25,.5,.75):
                            suffix=str(int(threshold*100))
                            row[f'leak_rate_{suffix}']=float(np.mean(residual[revealed]>threshold))
                            row[f'control_leak_rate_{suffix}']=float(np.sum((residual>threshold)*weights)/weights.sum())
                        row['model']=name; rows.append(row)
                        if erosion == 1 and k == 3:
                            archived[f'{case}_{i}_{m}_residual'] = residual.astype('float32')
                    if erosion == 1 and k == 3:
                        archived[f'{case}_{i}_revealed'] = revealed
                        archived[f'{case}_{i}_control_weights'] = weights.astype('float32')
                        archived[f'{case}_{i}_foreground'] = fg
                        snapshots.append((case,i,box,revealed,weights,fg))
    if not rows: raise RuntimeError('No valid newly revealed sky support; cannot score this clip')
    write_csv(out/'frames.csv',rows)
    groups=[]
    for case in CASES:
        for erosion in (0,1):
            for k in (1,3,5):
                for model in MODELS:
                    r=[x for x in rows if x['case']==case and x['erosion_px']==erosion and x['history_frames']==k and x['model']==model]
                    if not r: continue
                    keys=['revealed_residual','matched_control_residual','excess_residual','leak_rate_25','leak_rate_50','leak_rate_75']
                    groups.append(dict(case=case,erosion_px=erosion,history_frames=k,model=model,
                                       valid_frames=len(r),frames=[x['frame'] for x in r],total_revealed_px=sum(x['revealed_px'] for x in r),
                                       equal_frame_means={key:float(np.mean([x[key] for x in r])) for key in keys}))
    # Positive control: an ideal RGB-derived foreground map plus 50% of its old position.
    # Reference map has zero revealed-sky signal; injected stale foreground must give 0.5.
    control_checks=[]
    for case,i,box,rev,weights,fg in snapshots:
        old=rgb_masks(rgb[i-3],box)[1]
        ideal=fg.astype(float); injected=.5*ideal+.5*old
        assert np.all(ideal[rev]==0) and np.all(injected[rev]==.5)
        assert np.sum(injected*weights)==0
        control_checks.append(dict(case=case,frame=i,clean_excess=0.,synthetic_50pct_stale_excess=.5))
    np.savez_compressed(out/'diagnostic_arrays.npz',**archived)
    summary=dict(protocol='Custom RGB-revealed-sky residual diagnostic v1, NOT standard DBE/TAE or GT ghosting error',
                 primary_settings=dict(history_frames=3,erosion_px=1,min_revealed_pixels=10),
                 aggregation='Equal weight per valid frame; identical RGB masks and matched-control weights for both models',
                 groups=groups,synthetic_positive_controls=control_checks,
                 caveats=['RGB heuristic support is not semantic or depth ground truth','A residual can be edge blur, spatial spill, or ghosting; it does not establish temporal causation',
                          'Persistent-sky controls match distance only, not all edge orientation/appearance',
                          'No inference that lower residual means overall depth accuracy or all artifacts are better',
                          'Small regions, correlated pixels/frames; no statistical significance claim'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    fig,axes=plt.subplots(2,2,figsize=(13,8),squeeze=False)
    for q,case in enumerate(CASES):
        for name in MODELS:
            r=[x for x in rows if x['case']==case and x['erosion_px']==1 and x['history_frames']==3 and x['model']==name]
            axes[q,0].plot([x['frame'] for x in r],[x['revealed_residual'] for x in r],'o-',label=name)
            axes[q,1].plot([x['frame'] for x in r],[x['excess_residual'] for x in r],'o-',label=name)
        for j in (0,1):
            axes[q,j].set_title(f'Frames {case.replace("_","-")} | '+('revealed-sky residual' if j==0 else 'excess over matched persistent sky'))
            axes[q,j].set_xlabel('Source frame'); axes[q,j].set_ylabel('Fraction of current vehicle-sky contrast')
            axes[q,j].grid(alpha=.25); axes[q,j].legend()
        axes[q,1].axhline(0,color='gray',lw=1)
    fig.suptitle('Vehicle boundary residue diagnostic | 3-frame history, 1-pixel erosion\nRGB-derived regions; NOT a ground-truth ghosting score',fontsize=13)
    fig.tight_layout(rect=(0,0,1,.92)); fig.savefig(out/'diagnostic.png',dpi=180); plt.close(fig)
    # Mask audit contact sheets expose every primary-setting valid frame, not selected favorable frames.
    cols=4; nr=int(np.ceil(len(snapshots)/cols))
    fig,axes=plt.subplots(nr,cols,figsize=(16,3*nr),squeeze=False)
    for ax,(case,i,box,rev,weights,fg) in zip(axes.ravel(),snapshots):
        overlay=rgb[i].copy()
        overlay[fg]=(0.6*overlay[fg]+.4*np.array([255,180,0])).astype('uint8')
        overlay[weights>0]=(0.6*overlay[weights>0]+.4*np.array([0,100,255])).astype('uint8')
        overlay[rev]=[255,0,255]
        x1,y1,x2,y2=box
        ax.imshow(overlay[y1:y2,x1:x2],interpolation='nearest');ax.axis('off')
        ax.set_title(f'{case} | frame {i} | revealed n={rev.sum()}',fontsize=10)
    for ax in axes.ravel()[len(snapshots):]: ax.axis('off')
    fig.suptitle('RGB mask audit: magenta = revealed sky; blue = matched persistent sky; amber = vehicle-neighborhood support\nAll primary-setting valid frames; RGB heuristics are not ground truth',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(out/'mask_audit.png',dpi=150);plt.close(fig)
    manifest=dict(script_sha256=sha(Path(__file__)),input_sha256=inputs,normalization=norms,cases=CASES,
                  parameters=dict(sky_hsv=[[95,50,80],[120,255,255]],green_hsv=[[25,45,30],[95,255,255]],
                                  near_green_dilation_diameter=11,max_current_vehicle_distance_px=15,
                                  control_distance_bins_px=1,control_last_bin_at=20,minimum_control_pixels_per_bin=5,
                                  primary_history=3,sensitivity_history=[1,3,5],erosion_radii=[0,1],leak_thresholds=[.25,.5,.75]),
                  sources=['https://arxiv.org/html/2501.12375v1','https://arxiv.org/abs/1805.01328'],
                  inference_performed=False,original_results_unchanged=True,
                  protected_existing_vehicle_files_sha256=protected)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    for rel,d in {**inputs,**protected}.items(): assert sha(ROOT/rel)==d, rel
    for src,dst in zip(('frames.csv','summary.json','manifest.json'),exports):
        with dst.open('xb') as f:f.write((out/src).read_bytes())
    for src,dst in [('diagnostic.png',figure_path),('mask_audit.png',audit_path)]:
        with dst.open('xb') as f:f.write((out/src).read_bytes())
    print(json.dumps({'primary_groups':[g for g in groups if g['erosion_px']==1 and g['history_frames']==3],
                      'valid_primary_frames':len(snapshots),'positive_controls_passed':len(control_checks),
                      'old_vehicle_files_verified':len(protected)},indent=2))


if __name__=='__main__': main()
