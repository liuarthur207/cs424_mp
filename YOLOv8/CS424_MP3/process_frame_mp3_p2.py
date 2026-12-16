# UIUC CS 424 Machine Problems 
# Designed and developed by Md Iftekharul Islam Sakib, Ph.D. Student, CS, UIUC (miisakib@gmail.com) under the supervision of Prof. Tarek Abdelzaher, CS, UIUC (zaher@illinois.edu)

from IoTObjectDetection.IoTObjectDetectionModuleHelperFunctions import *
from IoTObjectDetection.TaskEntity import *

import math
import cv2
import numpy as np
import os

# read the input bounding box data from file
box_info = read_json_file('../../dataset/depth_clustering_detection_flat.json')
canvas_dir = "mp3_canvases" #folder creation for storing the canvas images
os.makedirs(canvas_dir, exist_ok=True)

def canvas_maker(parts):
    canvas_width = 640 #640px wide rows, can change if needed
    
    for part in parts: #increase width if crop > 640, shape1 is img width, shape0 is img height
        canvas_width = max(canvas_width, part["image"].shape[1])
        
    positions = []
    current_x = 0
    current_y = 0
    rheight = 0 #height of tallest crop in the current row
    uwidth = 0 #rightmost pos of any crop
    gap = 4 #4px gap between crops and rows
    
    for part in parts: #deciding crop positioning
        h, w = part["image"].shape[:2]
        if current_x + w > canvas_width: #if crop cant fit, move to next row
            current_x = 0
            current_y += rheight + gap
            rheight = 0
        positions.append((current_x, current_y))
        uwidth = max(uwidth, current_x + w) #space tracking for row and whole canvas
        rheight = max(rheight, h)
        current_x += w + gap #next available pos
    
    uheight = current_y + rheight #final height with last row
    canvas = np.zeros((uheight, uwidth, 3), dtype=np.uint8) #blank image first
    
    for i in range(len(parts)): #copying each crop into canvas
        crop = parts[i]["image"]
        height, width = crop.shape[:2]
        x, y = positions[i]
        canvas[y:y + height, x:x + width] = crop #rows, columns = [y, x]
        parts[i]["canvas_pos"] = [x, y, x + width, y + height] #crops bounding box in canvas
    
    return canvas
        
def process_frame(frame):
    """Process frame for scheduling.

    Process a image frame to obtain cluster boxes and corresponding scheduling parameters
    for scheduling. 

    Args:
        param1: The image frame to be processed. 

    Returns:
        A list of tasks with each task containing image_path and other necessary information. 
    """

    cluster_boxes_data = get_cluster_box_info(frame, box_info)

    task_batches = []
    parts = []
    source_boxes = []

    image = cv2.imread(frame.path)
    
    if image is None:
        raise ValueError(f"Could not read image: {frame.path}")

    frame_height, frame_width = image.shape[:2]

    for bb in cluster_boxes_data:
        x1, y1, x2, y2 = bb[:4]
        if x2 <= x1 or y2 <= y1:
            continue

        pad_x = max(4, math.ceil(0.10 * (x2 - x1)))
        pad_y = max(4, math.ceil(0.10 * (y2 - y1)))

        left = max(0, math.floor(x1) - pad_x)
        top = max(0, math.floor(y1) - pad_y)
        right = min(frame_width, math.ceil(x2) + pad_x)
        bottom = min(frame_height, math.ceil(y2) + pad_y)

        if left < right and top < bottom:
            parts.append({
                "image": image[top:bottom, left:right],
                "depth": bb[4],
            })
            source_boxes.append(list(bb[:5]))

    if not parts:
        return task_batches

    canvas = canvas_maker(parts)
    height, width = canvas.shape[:2]

    canvas_path = f"{canvas_dir}/canvas_{os.path.basename(frame.path)}"
    if not cv2.imwrite(canvas_path, canvas):
        raise RuntimeError(f"Couldn't save canvas: {canvas_path}")

    temp = TaskEntity(
        canvas_path,
        coord=[0, 0, width, height],
        depth=min(part["depth"] for part in parts),
    )

    temp.source_image_name = os.path.basename(frame.path)
    temp.source_boxes = source_boxes
    temp.canvas_positions = [part["canvas_pos"] for part in parts]

    task_batches.append(TaskBatch([temp], height, width, priority=height * width))
    return task_batches
    
