from pathlib import Path

project_root = Path(__file__).parent
dataset_root = Path(r"../datasets")
dataset_paths = {
    # Specify where are the roots of the datasets.
    'FR': dataset_root / "FantasticReality_v1",
    'IMD': dataset_root / "IMD2020",
    'CASIAv2': dataset_root / "CASIAv2",
    'CASIAv1': dataset_root / "CASIAv1",
    'NIST16': dataset_root / "NIST16",
    'Columbia': dataset_root / "Columbia",
    # 'Carvalho': dataset_root / "tifs-database",
    'tampCOCO': dataset_root / "tampCOCO",
    # 'compRAISE': dataset_root / "compRAISE",
    'COVERAGE': dataset_root / "COVERAGE",
    # 'CoMoFoD': dataset_root / "CoMoFoD_small_v2",
    # 'GRIP': dataset_root / "CMFDdb_grip",
    'DSO': dataset_root / "DSO",
    'SAVE_PRED': project_root / "output_pred"
}



