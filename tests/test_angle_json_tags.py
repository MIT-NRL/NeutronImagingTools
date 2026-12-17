import json

import numpy as np
import tifffile

from neutron_imaging_tools.workflow_runner import tiff_metadata


def test_json_motor_tags_preserve_both_stage_fields_and_readbacks(tmp_path):
    file=tmp_path/'projection.tif'
    metadata={'motors':{'SampleTheta1_VAL':20.,'SampleTheta1_RVAL':'19.98',
                        'SampleTheta2_VAL':4.,'SampleTheta2_RVAL':3.99},
              'DetectorPixelSize':19.6775,'unrelated':123456.}
    tifffile.imwrite(file,np.ones((4,6),np.uint16),description=json.dumps(metadata))
    actual=tiff_metadata(file,angle_key='SampleTheta2_RVAL')
    assert actual['angle_deg']==3.99
    assert actual['angle_fields']['SampleTheta1_RVAL']==19.98
    assert actual['pixel_size_um']==19.6775
