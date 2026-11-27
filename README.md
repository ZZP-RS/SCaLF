# TailDiff
This is the PyTorch implementation of the paper "Structure-aware Contrastive Learning with Length-adaptive Fusion for Next POI Recommendation of Long-Tail Users".
---

## Datasets
We evaluate SCaLF on four real-world POI check-in datasets:

- **Foursquare-NYC**: POI check-in data from New York City 
- **Foursquare-TKY**: POI check-in data from Tokyo  
- **Yelp-New Orleans**: POI check-in data from New Orleans 
- **Yelp-Philadelphia**: POI check-in data from Philadelphia  

Each dataset consists of chronological user check-in sequences, where each POI is associated with user interaction histories. All datasets are preprocessed with unified indexing (user/POI IDs start from 1).
### Dataset Statistics

| Dataset          | #Users | #POIs |    #Check-in   |
|------------------|--------|-------|----------------|
| Foursquare-NYC   |  1083  | 4638  |     142968     |
| Foursquare-TKY   |  2292  | 5930  |     407974     |
| Yelp-New Orleans |  5510  | 1515  |     119526     |
| Yelp-Philadelphia|  10105 | 2966  |     285074     |

## Code Structure
Main files and directories:

- `main.py`
- `models.py`
- `modules.py`
- `datasets.py`
- `utils.py`
- `trainers.py`
- `data_augmentation.py`
- `data/`  # Preprocessed datasets

## SCaLF Overview

SCaLF consists of three main components:

1. **Structure-aware Semantic Neighborhood Construction**  
   Constructs POI semantic neighborhoods by integrating multimodal similarities with POI clustering constraints.

2. **Structure-guided Sequence Augmentation and Length-adaptive Fusion**  
   Generates augmented interaction sequences through structure-guided substitution and insertion, and adaptively fuses the original and augmented sequence representations according to sequence length.

3. **Instance-level Contrastive Learning**  
   Enhances user preference representations by maximizing the agreement between two augmented views of the same user while distinguishing representations of different users.

Key file roles:

- `main.py`: Serves as the program entry point and configures dataset loading, model training, and evaluation. 
- `datasets.py`: Loads and processes user–POI interaction sequences and multimodal POI representations.  
- `data_augmentation.py`: Implements structure-aware semantic neighborhood construction and structure-guided sequence augmentation through substitution   and insertion operations.  
- `models.py`: Defines the SCaLF sequential recommendation model, including multimodal representation learning and length-adaptive fusion.  
- `modules.py`: Implements the neural network components and supporting modules used in the recommendation and contrastive learning processes.  
- `trainers.py`: Handles model training and optimization, including the recommendation and instance-level contrastive objectives, as well as validation and testing.
- `utils.py`:  Provides utility functions for random seed initialization, data processing, evaluation metrics, and other supporting operations.

Simplified execution overview:
 `main.py → datasets.py / data_augmentation.py → models.py → trainers.py / modules.py → utils.py`.



## Model Training
To train our model  on the four POI  datasets(with default hyper-parameters):

```bash
# Train on Foursquare-NYC dataset
python main.py --dataset NYC

# Train on Foursquare-TKY dataset
python main.py --dataset TKY

# Train on Yelp-New Orleans dataset
python main.py --dataset new_orleans

# Train on Yelp-Philadelphia dataset
python main.py --dataset philadelphia