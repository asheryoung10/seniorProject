"""Apply supplied rectification exactly and diagnose valid pixels on actual images."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from calibration_validation import inspect_calibration, rectification_maps


def title(image, text):
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    bar = np.full((34, image.shape[1], 3), 245, np.uint8)
    cv2.putText(bar, text, (10,23), cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,20),1,cv2.LINE_AA)
    return cv2.vconcat([bar,image])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    model = json.loads(Path(args.calibration).read_text())
    root, output = Path(args.data_root).resolve(), Path(args.output)
    if root != Path(model['source']).resolve():
        raise ValueError('Data root differs from intended recording')
    output.mkdir(parents=True, exist_ok=True)
    report = inspect_calibration(model)
    width, height = model['image_size']
    maps = rectification_maps(model)
    valid_masks = [(np.isfinite(mx) & np.isfinite(my) & (mx >= 0) & (mx < width-1)
                    & (my >= 0) & (my < height-1)) for mx, my in maps]
    report['valid_source_pixel_fraction'] = dict(left=float(valid_masks[0].mean()), right=float(valid_masks[1].mean()))
    report['both_maps_valid_fraction_same_grid'] = float((valid_masks[0] & valid_masks[1]).mean())
    if min(report['valid_source_pixel_fraction'].values()) < .5:
        report['vo_allowed'] = False
        report['errors'].append('Less than half the rectified output samples valid source pixels in at least one camera')
    files = sorted((root/'left').glob('*.png'), key=lambda path:int(path.stem))
    selected = [files[i] for i in np.linspace(0,len(files)-1,3,dtype=int)]
    report['sample_frame_ids'] = [int(path.stem) for path in selected]
    report['source'] = str(root)
    report['matrices_applied_as_provided'] = True
    for path in selected:
        images = [cv2.imread(str(p),0) for p in [path,root/'right'/path.name]]
        if any(image is None or image.shape != (height,width) for image in images):
            raise ValueError(f'Invalid input pair: {path.name}')
        rectified = [cv2.remap(image,*mapping,cv2.INTER_LINEAR) for image,mapping in zip(images,maps)]
        before = title(cv2.hconcat(images),f'Raw left / right | stereo_export 2 frame {path.stem}')
        after = title(cv2.hconcat(rectified),'Provided rectification applied unchanged | NOT APPROVED FOR VO')
        combined = cv2.vconcat([before,after])
        if not cv2.imwrite(str(output/f'rectification_check_{path.stem}.png'),combined):
            raise RuntimeError('Failed to save comparison')
    mask_image = cv2.hconcat([mask.astype(np.uint8)*255 for mask in valid_masks])
    if not cv2.imwrite(str(output/'valid_source_masks.png'),mask_image):
        raise RuntimeError('Cannot save valid-source masks')
    (output/'rectification_check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
