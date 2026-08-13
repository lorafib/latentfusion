import math
import os
import signal
import subprocess
import sys
import itertools
import shutil
from pprint import pprint
import stat
import configargparse
from datetime import datetime
from pathlib import Path
import yaml
import ast

from copy import deepcopy
REPO_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = Path(__file__).resolve().parent/"output"
DATA_ROOT = Path("/path/to/datasets/") # TODO: set to your datasets path
CHKPT_ROOT = Path("/path/to/checkpoints/") # TODO: set to your checkpoint path
CONDA_ENV_ROOT = Path("/path/to/conda_envs/fus3d") # TODO: set to your conda env path

def merge_dicts(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        result = deepcopy(a)
        for k, v in b.items():
            if k in result and isinstance(result[k], dict) and isinstance(v, dict):
                result[k] = merge_dicts(result[k], v)
            else:
                result[k] = deepcopy(v)
        return result
    return deepcopy(b)

def parse_combination(combi:list):
    params = {}
    for c in combi:
        for v in c.split("+"):
            try:
                keys = v.replace(" ", "").split(":")[0].split(".")
                val = v.replace(" ", "").split(":")[1]
            except:
                print("error when parsing:", v)
                exit()
            
            # try to parse the value as a literal
            try:
                val = ast.literal_eval(val)
            except: 
                pass

            # create nested dict
            p_lvl = {keys[-1]: val}
            for key in reversed(keys[:-1]):
                p_lvl = {key: p_lvl}
            
            # merge
            params = merge_dicts(params, p_lvl)

    return params

def gen_yaml_config(base_config_file, new_yaml_file, additional_fields):
    
    # Load the YAML file
    with open(base_config_file, 'r') as file:
        config = yaml.safe_load(file)

    # Ensure that the config loaded is a dictionary
    if not isinstance(config, dict):
        raise ValueError("Expected the YAML content to be a dictionary.")

    # append/overwrite config and dataset 
    config = merge_dicts(config, additional_fields)
    
    # write the updated config back to a new YAML file
    with open(new_yaml_file, 'w') as file:
        file.write("# @package _global_\n\n")
        if "defaults" in config:
            yaml.dump({"defaults": config["defaults"]}, file, default_flow_style=False)
            config.pop("defaults", None)  # Remove defaults from the main config
        yaml.dump(config, file, default_flow_style=False)

NODES=1
GPUS=4

def gen_slurm_preamble_debug(job_name, std_out_file):
    return (f"#!/bin/bash -l\n"
            f"#SBATCH --nodes={NODES}\n"
            f"#SBATCH --ntasks=1\n"
            # f"#SBATCH --cpus-per-task=8\n"
            # f"#SBATCH --partition=a100\n"
            # f"#SBATCH --gres=gpu:a100:1\n"
            f"#SBATCH --partition=a40\n"
            f"#SBATCH --gres=gpu:a40:1\n"
            f"#SBATCH --time 1:59:00\n"
            # f"#SBATCH --time 8:00:00\n"
            # f"#SBATCH --time 24:00:00\n"
            # f"#SBATCH --constraint=a100_80\n"
            f"#SBATCH --job-name={job_name}\n"
            f"#SBATCH --output=\"{std_out_file}\"\n"
            # f"#SBATCH --error=\"{output_dir}/error_messages.err\"\n"
            f"#SBATCH --error=\"{std_out_file}\"\n"
            f"\n"
            f"# To start the batch job with a clean environment, it is recommended to add #SBATCH --export=NONE and unset SLURM_EXPORT_ENV\n"
            f"unset SLURM_EXPORT_ENV\n")

def gen_slurm_preamble_multigpu(job_name, std_out_file, time="1:59:00", gpu="a40", num_gpus=GPUS, constraint=False):
    slurm_config = (f"#!/bin/bash -l\n"
            f"#SBATCH --nodes={NODES}\n"
            f"#SBATCH --ntasks-per-node=16\n"
            # f"#SBATCH --partition=a100\n"
            # f"#SBATCH --gres=gpu:a100:1\n"
            f"#SBATCH --partition={gpu}\n"
            f"#SBATCH --gres=gpu:{gpu}:{num_gpus}\n"
            f"#SBATCH --time {time}\n"
            # f"#SBATCH --time 8:00:00\n"
            # f"#SBATCH --time 24:00:00\n"
            )
    slurm_config += (f"#SBATCH --constraint=el9,a100_80\n" if constraint else f"#SBATCH --constraint=el9\n")
    slurm_config += (
            f"#SBATCH --job-name={job_name}\n"
            f"#SBATCH --output=\"{std_out_file}\"\n"
            # f"#SBATCH --error=\"{output_dir}/error_messages.err\"\n"
            f"#SBATCH --error=\"{std_out_file}\"\n"
            f"\n"
            f"# To start the batch job with a clean environment, it is recommended to add #SBATCH --export=NONE and unset SLURM_EXPORT_ENV\n"
            f"unset SLURM_EXPORT_ENV\n")
    return slurm_config
    
def gen_slurm_preamble(job_name, std_out_file, run_mode="run_multi"):
    time="XX:XX:XX"
    constraint=False
    if "debug" in run_mode:
        time = "1:59:00"
    elif "run" in run_mode:
        time = "23:59:00"
    if "a100" in run_mode:
        gpu = "a100"
        constraint = "a100_80" in run_mode
    else:
        gpu = "a40"
    if "multi" in run_mode:
        num_gpus=GPUS
    else:
        num_gpus=1

    return gen_slurm_preamble_multigpu(job_name, std_out_file, time, gpu, num_gpus=num_gpus, constraint=constraint)
        
    if "run" in run_mode:
        return gen_slurm_preamble_multigpu(job_name, std_out_file, time, gpu, num_gpus=num_gpus, constraint=constraint)
    else:
        return gen_slurm_preamble_debug(job_name, std_out_file)
    
loop_pid=0
def gen_copy_archived_dataset(src_dir, dst_dir):
    global loop_pid
    loop_pid += 1
    return (
        f"############################## Copy Data ##############################\n"
        f"mkdir -p {dst_dir}\n"
        f"echo \"Copy {src_dir} -> {dst_dir}\"\n"
        f"time ( ls {src_dir} | \\\n"
        f"    parallel --progress 'cat {src_dir}/{{}} | tar --warning=no-unknown-keyword -xv -C {dst_dir} > /dev/null' ) \n" 
            
        f"\n"
    ), f"LOOP_PID{loop_pid}"
    
    # f"for archive in {src_dir}/*; do \n"
    #     f"  echo $(basename $archive) \n"     
    #     f"  time cat $archive | tar --warning=no-unknown-keyword -xv -C {dst_dir} > /dev/null\n"
    #     f"  touch {dst_dir}/$(basename $archive).done\n"        
    #     f"done & # !! launch in background\n" # !! launch in background
    #     f"LOOP_PID{loop_pid}=$!\n"    
    
def gen_back_copy_result(tmp_experiment_dir, results_output_dir):
    return ("\n"
        f"\n############################## Start Automatic Back copying ##############################\n"
        f"echo \"Start Background copy  from AlexExperiments -> EvergreenExperiments\"\n"
        f"while /bin/true; do\n"
        f"  rsync -rLt --chmod=g+w --inplace --no-whole-file $TMPDIR/experiments/* {results_output_dir}\n"
        f"  sleep 20\n"
        f"  if test -f \"{tmp_experiment_dir}/reco_done\"; then\n"
        f"      rsync -rLt --chmod=g+w --inplace --no-whole-file $TMPDIR/experiments/* {results_output_dir}\n"
        f"      break\n"
        f"  fi\n"

        f"done &\n"
        f"LOOP_PID=$!\n"
        f"echo \"Loop id: $LOOP_PID\"\n"
    )

def gen_load_modules():
    
    return (
        f"\n############################## Run  ##############################\n"
        # f"module load cuda/12.1.1\n"
        # f"module load gcc/11.2.0\n"
        f"export TORCH_CUDA_ARCH_LIST=\"8.0\"\n"
        # Compute nodes have no internet: resolve Hugging Face repo ids from the
        # shared cache only, and fail fast instead of hanging when one is absent.
        f"export HF_HOME=\"${{HF_HOME:-{CHKPT_ROOT}/huggingface_cache}}\"\n"
        f"export HF_HUB_OFFLINE=\"${{HF_HUB_OFFLINE:-1}}\"\n"
        f"export TORCH_HOME=\"${{TORCH_HOME:-{CHKPT_ROOT}/torch_hub}}\"\n"
        f"source $( ~/miniconda3/bin/conda info --base)/bin/activate {CONDA_ENV_ROOT}\n"
    )


if __name__ == "__main__":
    p = configargparse.ArgumentParser()
    p.add_argument('--combination_script', required=True, help="--combination_script adaptive_mesh+glob_scale_mlp", type=str)
    p.add_argument('--experiment_name', required=True, help="--experiment_name admesh+mlptransferfunc", type=str)
    p.add_argument('--base_config', required=True, help='name of the yaml file in config dire e.g. train_config_objaverse_stage1')
    p.add_argument('--mode', required=True, help="--mode [debug|run]", type=str)
    # # p.add_argument('--client_id', default=0, type=int)

    args = p.parse_args()
    
    ## global paths
    # where is code
    alex_code_root_dir =  REPO_ROOT
    # base dir of where to write output to 
    results_output_dir = OUTPUT_ROOT
    # dir of all experiments that were/ are run
    alex_experiment_basedir = REPO_ROOT/"generated_cluster_experiments"
    # base directory the data is copied from
    alex_data_basedir = DATA_ROOT
    alex_chkpt_basedir = CHKPT_ROOT
    alex_config_dir = REPO_ROOT/"config/experiment/"
    
    # experiment is the global name of this batch, job name is specific to one signle configuration
    experiment_name = args.experiment_name
    alex_experiment_dir = alex_experiment_basedir / experiment_name
    os.makedirs(alex_experiment_dir, exist_ok=True)
    
    # copied experiment code 
    experiment_code_root_dir = f"{results_output_dir/experiment_name}/recording/"
    
    # job lists, outputs of this script
    job_script_list = []
    std_out_list = []

    # import arg combinations and current datasets
    combs = __import__("combinations." + args.combination_script, fromlist=['CreateArgsMatrix', 'SceneList'])
    CreateArgsMatrix = getattr(combs, 'CreateArgsMatrix')
    arg_combination_lists = CreateArgsMatrix(alex_chkpt_basedir)
    TrainDatasetArgsStr = getattr(combs, 'TrainDatasetArgsStr')
    TestDatasetArgsStr  = getattr(combs, 'TestDatasetArgsStr')
    TrainDatasetList = getattr(combs, 'TrainDatasetList')
    TestDatasetList  = getattr(combs, 'TestDatasetList')
    
    # copy current state of code
    os.system(f"cd {REPO_ROOT} && "+
        f"python ./copy_code_dir.py --output_dir {experiment_code_root_dir} --input_dir {alex_code_root_dir} --file_patterns '**.py' '**.cpp' '**.cu' '**.yaml' '**.so'")

    now = datetime.now()
    for job_idx, combi in enumerate(arg_combination_lists):
        # dataset_name = Path(dataset_name)

        # job and experiment names
        date_time = now.strftime("%F_%H-%M-%S")
        job_name = date_time + f"_{experiment_name}_{job_idx:03d}"
        
        # job specific dirs
        alex_job_dir = alex_experiment_dir / job_name
        os.makedirs(alex_job_dir, exist_ok=False)
        tmp_job_dir  = f"$TMPDIR/experiments/{experiment_name}/{job_name}" # will be created via script
        tmp_data_basedir    = "$TMPDIR/datasets/"
        
        
        # create config
        job_specific_config = {}
        
        # output config to be appended
        job_specific_config.update({
                "exp_name": experiment_name, 
                "logdir": f"{tmp_job_dir}/logs", "output_dir": tmp_job_dir,
                "hydra": {  "verbose": True,   "run": {"dir": tmp_job_dir}},
                "wandb": {  "name": experiment_name,   "tags": ["dummy_tag"]}
        })
        # datasets to be appended to config
        params = parse_combination(TrainDatasetArgsStr(tmp_data_basedir))
        job_specific_config = merge_dicts(params, job_specific_config)
        
        # job params added or updated
        params = parse_combination(combi)
        job_specific_config = merge_dicts(params, job_specific_config)

        
        # create yaml files for training
        # TODO: make combinable with combination scripts... combination script can't deal with hierarchical configs
        gen_yaml_config(base_config_file=f"{alex_config_dir}/{args.base_config}.yaml",
                        new_yaml_file=f"{experiment_code_root_dir}/config/experiment/job_config_{job_idx:03d}.yaml.template",
                        additional_fields=job_specific_config)
        gen_yaml_config(base_config_file=f"{alex_config_dir}/{args.base_config}.yaml",
                        new_yaml_file=f"{alex_job_dir}/job_config_{job_idx:03d}.yaml.template",
                        additional_fields=job_specific_config)
        
        
        
        
        
        # TODO append job specific config to yaml
        # f"--nproc_per_node {NODES*GPUS if 'multi' in args.mode else 1}",
        # f"--batch_size {8 if 'a100' in args.mode else 4}"
        # "--train_dataset "+ TrainDatasetArgsStr(tmp_data_basedir) + " ",
        # "--test_dataset "+ TestDatasetArgsStr(tmp_data_basedir) + " ",
        # "--output_dir "+ tmp_job_dir + " ",
        
        # alex_commands +=  combi #TODO append to new yaml which is save in output dir

        # actual command
        alex_commands = [# distributed stuff
                            f"cd {experiment_code_root_dir} \n"+
                            f"OMP_NUM_THREADS={16*GPUS} CUDA_LAUNCH_BLOCKING=1 NCCL_DEBUG=TRACE TORCH_DISTRIBUTED_DEBUG=DETAIL HYDRA_FULL_ERROR=1 GLOG_minloglevel=1 WANDB_MODE=offline PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "+ " ",
                            f"torchrun --nnodes=1 --nproc_per_node {NODES*GPUS if 'multi' in args.mode else 1}  --rdzv_id=test --rdzv_backend=c10d --rdzv-endpoint=localhost:2${{SLURM_JOB_ID: -4}}"+ " ",
                            f"-m src.main +experiment=job_config_{job_idx:03d} +hydra.job.config.store_config=false"
                        ]

        ######################################
        # # TODO generate slurm job files
        # # eval job
        # slurm_eval_job_file = alex_job_dir / "eval.job" 
        # std_out_file = alex_job_dir / "eval_stdout.txt"
        # print(slurm_eval_job_file)
        # with open(slurm_eval_job_file, 'w') as f:
        #     # preamble        
        #     f.write( gen_slurm_preamble(job_name, std_out_file, "debug") )
        #     # start
        #     f.write( gen_load_modules())  
        #     f.write( f"python {alex_code_root_dir}/eval.py --exp_path {results_output_dir/experiment_name/job_name} \n" )
        
            
        
        # run job
        std_out_file = results_output_dir/ experiment_name / f"{job_name}_stdout.txt"
        slurm_job_file = alex_job_dir / "run.job" 
        print(slurm_job_file)
        
        with open(slurm_job_file, 'w') as f:
            # preamble        
            f.write( gen_slurm_preamble(job_name, std_out_file, args.mode) )
            
            

            # # TODO start eval after this job is done
            # f.write(f"sbatch --dependency afterany:${{SLURM_JOB_ID}} {slurm_eval_job_file}  \n")
            # f.write(f"echo \"Start {slurm_eval_job_file} after this job ${{SLURM_JOB_ID}} \" \n")

            # Every path below is built from $TMPDIR (node-local scratch, set by Slurm).
            # With TMPDIR unset or empty - a login-node run, or `--export=NONE` without
            # Slurm's own environment - `mkdir -p $TMPDIR/experiments/...` degrades to
            # `mkdir -p /experiments/...` and the sed below rewrites the job config to
            # the same nonsense. Fail before anything is written instead.
            f.write("\n"
                    "# node-local scratch; every output path below depends on it\n"
                    ": \"${TMPDIR:?TMPDIR is unset or empty - run this as a Slurm job "
                    "(sbatch), not directly}\"\n"
            )

            # create output dirs @ alex + stdout_file
            f.write("\n"
                    f"mkdir -p \"{tmp_job_dir}\"\n"
                    f"mkdir -p \"{tmp_data_basedir}\"\n"
                    "\n"
            )

            f.write("# replace job config file and fill in the job id\n")
            f.write(f"cp {experiment_code_root_dir}/config/experiment/job_config_{job_idx:03d}.yaml.template {experiment_code_root_dir}/config/experiment/job_config_{job_idx:03d}.yaml\n")
            # Replace $TMPDIR in the job config file with the value of the environment variable TMPDIR
            f.write(f"sed -i \"s|\\$TMPDIR|$TMPDIR|g\" \"{experiment_code_root_dir}/config/experiment/job_config_{job_idx:03d}.yaml\"\n\n")

            # dataset copy
            # train
            copy_pids = []
            for dset, val in TrainDatasetList().items():
                if "splits_subdir" in val:
                    f.write( f"mkdir -p {tmp_data_basedir}/{dset}/{val['splits_subdir']}\n" )
                    f.write( f"cp {alex_data_basedir}/{dset}/{val['splits_subdir']}/* {tmp_data_basedir}/{dset}/{val['splits_subdir']}\n")
                copy_str, copy_pid = gen_copy_archived_dataset(
                    # src
                    f"{alex_data_basedir}/{dset}/{val['archive_subdir']}",
                    # dst
                    f"{tmp_data_basedir}/{dset}/{val['dst_subdir']}"
                ) 
                f.write( copy_str )
                copy_pids += [copy_pid]

            # val
            for dset, val in TestDatasetList().items():
                if "splits_subdir" in val:
                    f.write( f"mkdir -p {tmp_data_basedir}/{dset}/{val['splits_subdir']}\n" )
                    f.write( f"cp {alex_data_basedir}/{dset}/{val['splits_subdir']}/* {tmp_data_basedir}/{dset}/{val['splits_subdir']}\n")
                copy_str, copy_pid = gen_copy_archived_dataset(
                    # src
                    f"{alex_data_basedir}/{dset}/{val['archive_subdir']}",
                    # dst
                    f"{tmp_data_basedir}/{dset}/{val['dst_subdir']}"
                ) 
                f.write( copy_str )
                copy_pids += [copy_pid]
                
            # copy output of prevous run to tmp dir for easy train resume
            # TODO find where state is saved and copy
            f.write( f"# copy state if exists for train resume\n")
            f.write( f"rm {results_output_dir/experiment_name/job_name}/reco_done\n")
            f.write( f"cp -R {results_output_dir/experiment_name/job_name}/* {tmp_job_dir}/\n")
            # background back copy
            f.write( gen_back_copy_result(tmp_job_dir, results_output_dir))   
            
            # # wait for copy if wanted  
            # for copy_pid in copy_pids:
            #     f.write(f"wait ${copy_pid}\n")                  
            
            # start
            f.write( gen_load_modules())  
            

            for arg in alex_commands:
                if str(arg).startswith("--"): f.write("\t")
                f.write(arg + " \\\n")
            f.write("|| :\n") #
                
                

            f.write("\n"
                f"echo \"reco done. creating done file\"\n"
                f"touch {tmp_job_dir}/reco_done\n"
                f"wait $LOOP_PID\n"
                f"echo \"all done... exiting\"\n"
                )
            
         # make the out_file executable
        st = os.stat(slurm_job_file)
        os.chmod(slurm_job_file, st.st_mode | stat.S_IEXEC)

                
        job_script_list += [slurm_job_file]        
        std_out_list += [std_out_file]
        
    # cleanup softlinds
    for idx, std_out_file in enumerate(std_out_list):
        ln_file = alex_experiment_dir / f"std_out_ln_{idx}.txt"
        if os.path.islink(ln_file):
            os.remove(ln_file)
        assert not os.path.exists(ln_file)
        os.symlink(std_out_file, ln_file)
        
        ln_file = alex_job_dir / f"std_out_ln.txt"
        if os.path.islink(ln_file):
            os.remove(ln_file)
        assert not os.path.exists(ln_file)
        os.symlink(std_out_file, ln_file)


    # create shell script to sbatch all jobs
    run_file = alex_experiment_dir / "run_last_batch.sh"
    with open(run_file, 'w') as f:
        f.write(
            f"#!/bin/bash\n"
            f"\n"
        )
        for script in job_script_list:
            f.write("echo \"Running Experiment: " + str(script) + "\"\n")
            f.write("sbatch " + str(script) + "\n")
            f.write("sleep 15\n")
            f.write("\n")
    st = os.stat(run_file)
    os.chmod(run_file, st.st_mode | stat.S_IEXEC)

    print("You can start the batch now with:")
    print(run_file)
