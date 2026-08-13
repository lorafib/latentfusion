import math
import os
import signal
import subprocess
import sys
import itertools
from pprint import pprint


try:
    from combinations import CreateCombinations
except:
    from .combinations import CreateCombinations
    

    
def CreateArgsMatrix(ckpt_dir):    
    test_sets  = TestDatasetList()
    test_sets_str = ""
    for v in test_sets.values(): test_sets_str += v["args_str"] + " + "
    test_sets_str = test_sets_str[:-3]
    
    # BEWARE OF SPACES! WILL BE REMOVED DURING PARSING!
    train_args = [
        [
          "test.write_sdfs: False",
        ],
        [
            "checkpointing.every_n_train_steps: 500 +  trainer.val_check_interval: 250 ", # first validate, then checkpoint if after checkpoint process get's killed 
        ],
       
        [
            "checkpointing.pretrained: /path/to/checkpoints/sdf_stage1_objaverse.ckpt"
        ],
        [
            "dataset.objaverse.jitter_bbox: False",
            "dataset.objaverse.jitter_bbox: True"
               
        ],
        [
            "model.encoder.num_attrib_3d_features: 1" #(sdf+color)",
        ],

    ]
    
    arg_list = CreateCombinations(train_args)  
    return arg_list

def TrainDatasetList():
    return {
        "trellis_objaverse" : {
            "archive_subdir": "archives_w_vis_meshes/",
            "dst_subdir": "",
            "splits_subdir": "splits/",
            "args_str": "dataset.objaverse.roots: ['{}/trellis_objaverse/']",
        }
    }
    
def TrainDatasetArgsStr(root_dir):
    train_sets  = TrainDatasetList()
    train_sets_str = []
    for v in train_sets.values(): 
        train_sets_str += [v["args_str"].format(root_dir)]
    return train_sets_str

def TestDatasetArgsStr(root_dir):    
    test_sets  = TestDatasetList()
    test_sets_str = ""
    for v in test_sets.values(): test_sets_str += v["args_str"].format(root_dir) + " + "
    test_sets_str = test_sets_str[:-3] #+ "\""
    return test_sets_str

def TestDatasetList():
    return {
        
    }
        
if __name__ == "__main__":
    
    print("Num_total runs:", len(CreateArgsMatrix("")))