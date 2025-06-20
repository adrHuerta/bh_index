# bh_index

## Code

**`bh_index`** contains Python scripts that implement the BH Index algorithm, which automatically tracks the position of the Bolivian High (BH) in terms of latitude, longitude, and altitude. The BH is an upper-tropospheric anticyclonic circulation associated with the South American Monsoon System and has an important influence on the seasonal hydroclimatology of the Andes.

The `test/` directory provides scripts with a step-by-step guide to analyze the relationship between the BH position and:

- Precipitation (gridded data), and
- Streamflow (vector-based data linked to river segments from shapefiles).

## Repository structure

```text
bh_index/
│
├── data/                   # Sample datasets
│
├── src/		    # Source code modules
│   └── bh_index.py         # Functions for BH index
│
├── test/                   # Example scripts
│   ├── 0_preprocessing.py
│   ├── 1_bh_index.py
│   ├── 2_validation.py
│   ├── 3_relationship.py
│   └── 4_enso.py
│
├── BH_validation.xlsx      # Validation of algorithm
├── requirements.txt        # Required Python libraries
└── README.md               # Project documentation
```

## Data

## Reference

## Acknowledgements
