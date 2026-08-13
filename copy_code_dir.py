import glob
import os
import shutil
import argparse

def record_files_of_type(src, dest, file_pattern):
    for file_path in glob.glob(os.path.join(src, "**/", file_pattern), recursive=True): 
        new_path = file_path.replace(src, dest+"/")
        os.makedirs(os.path.dirname(new_path), exist_ok=True)
        # print( " copy ", file_path, new_path)
        shutil.copy(file_path, new_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser('Spann3R training', add_help=False)
    # output dir 
    parser.add_argument('--output_dir', help='/path/to/<exp_name> path where to save the output', type=str)
    parser.add_argument('--input_dir', help='/path/to/<repo_name> dir that is saved', type=str)
    parser.add_argument('--file_patterns', help="file pattern to be saved (eg. *.py, *.yaml, ...), is simply fed in to glob....", type=str, nargs="+")
    args = parser.parse_args()
    
    print("Run: python ./copy_code_dir.py --output_dir", args.output_dir)

    # record py files
    file_path_all =[ args.input_dir ]
    record_dir = args.output_dir 
    os.makedirs(record_dir, exist_ok=True)
    for file_path in file_path_all:
        print("Record python files")
        for file_pattern in args.file_patterns:
            record_files_of_type(file_path, record_dir, file_pattern)
        
        print("Record git diff and current log ")
        os.system(f'cd {file_path} && git diff > {record_dir}/git_diff.diff')
        os.system(f'cd {file_path} && git log -n 5 > {record_dir}/git_log5.txt')