import glob
import json
import os.path
import random
import shutil
import time
from multiprocessing import Process
from multiprocessing import Queue
import multiprocessing

BATCH_SIZE=48
TEMP_DIR = "/home/niklas/Documents/privat/repositories/py_bullet/output/tmp"
BATCH_DIR= "/home/niklas/Documents/privat/repositories/py_bullet/output/batches"
BUFFER_SIZE = 10


def count_entries():
    num_entries = 0
    for file in tqdm(glob.glob("logs/*.json"), "Counting files"):
        with open(file) as f:
            data = json.load(f)
            num_entries += len(data)
    return num_entries


def assign_batches_to_entries(collision_points_files, batches):
    tmp_index = 0
    for file in tqdm(collision_points_files, desc="Sorting json to batches"):
        output = []
        with open(file) as f:
            data = []
            try:
                data = json.load(f)
            except Exception as e:
                print(e)
            random.shuffle(data)
            for data_entry in data:
                if not batches:
                    break
                data_entry["filename"] = file
                data_entry["batch"] = batches.pop()
                output.append(data_entry)
            with open(TEMP_DIR + f"/tmp_{tmp_index}.json", "w") as f:
                json.dump(output, f)
            tmp_index += 1

def create_batches(num_batches, buffer = BUFFER_SIZE):
    tmp_files = glob.glob(TEMP_DIR + "/*.json")
    random.shuffle(tmp_files)
    batch_buckets = [[] for _ in range(num_batches)]
    num_loads = 0
    for file in tqdm(tmp_files, "Creating batches"):
        with open(file) as f:
            data = json.load(f)
        for data_entry in data:
            batch = data_entry["batch"]
            batch_buckets[batch].append(data_entry)
        num_loads += 1
        if num_loads > buffer:
            sync_batches(batch_buckets)
            batch_buckets = [[] for _ in range(num_batches)]
            num_loads = 0
    sync_batches(batch_buckets)

def sync_batch(item):
    batch_data, number= item
    path = f"/home/niklas/Documents/privat/repositories/py_bullet/output/batches/batch_{number}.json"
    try:
        with open(path, "r") as f:
            current_content = json.load(f)
    except FileNotFoundError:
        current_content = []
    current_content += batch_data
    with open(path, "w") as f:
        json.dump(current_content, f)
    


def sync_batches(batches):
    queue = []
    for batch in tqdm(range(len(batches)), desc="Preparing batches"):
        queue.append((batches[batch], batch))
    with multiprocessing.Pool(processes=10) as pool:
        ans = list(tqdm(pool.imap(sync_batch, queue), total=len(queue), desc="Writing batches"))
    
    
if __name__ == "__main__":
    from tqdm import tqdm
    num_batches = count_entries() // BATCH_SIZE
    print(f"Creating {num_batches} batches")
    collision_data_files = glob.glob("logs/*.json")
    collision_data_files = list(filter(lambda f: "collision_points" not in f, collision_data_files))
    output = []
    for file in tqdm(collision_data_files, desc="Processing JSON files"):
        with open(file) as f:
            data = []
            try:
                data = json.load(f)
            except Exception as e:
                print(e)
            for data_entry in data:
                data_entry["filename"] = file
                output.append(data_entry)


    with open("final_output.json", "w") as f:
        json.dump(output, f)

    collision_points_files = glob.glob("logs/*.json")
    random.shuffle(collision_points_files)
    collision_points_files = list(filter(lambda f: "collision_points" in f, collision_points_files))
    batches = [i for i in range(num_batches)]*BATCH_SIZE
    random.shuffle(batches)
    assign_batches_to_entries(collision_points_files, batches)
    create_batches(num_batches)

