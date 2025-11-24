from pathlib import Path
import pandas as pd

import settings as s
from src.format_utils import clean_string, remove_duplicates


def get_data_root() -> Path:
    """Gets the root data dir from the settings module."""
    return s.DATA_DIR


class PathologyLoader:
    def __init__(self, pathologies_file: str | Path):
        self.df = self._load_pathologies(pathologies_file)

    def _load_pathologies(self, pathologies_file: str | Path) -> pd.DataFrame:
        """Private method to load and clean pathologies from a CSV file."""
        df = pd.read_csv(pathologies_file)
        df["pathology"] = df["pathology"].apply(lambda x: clean_string(x))

        # Drop duplicate pathologies
        df = df.drop_duplicates(subset=["pathology"]).reset_index(drop=True)

        return df

    @property
    def pathologies(self) -> list:
        """Return the list of candidate pathologies."""
        return self.df["pathology"].tolist()

    @property
    def pathologies_str(self) -> str:
        """Return the candidate pathologies as a string formatted to be used in an LLM prompt."""
        return self.prepare_pathologies(self.pathologies)

    @staticmethod
    def prepare_pathologies(pathologies: list[str]) -> str:
        """Formats pathologies as a list of strings with numbers in front, to use in an LLM prompt."""
        pathology_list = []
        for i, pathology in enumerate(pathologies):
            # Add number in front
            pathology_list.append(f"{i + 1}. {pathology}")

        return " \n ".join(pathology_list)


def create_pathologies_path(subspecialty: str, modality: str) -> Path:
    """Creates the path to the pathologies file."""
    if modality is None:
        modality = "other"

    path = get_data_root() / "gpt4" / subspecialty / "pathologies" / modality / f"{subspecialty}_pathologies_{modality}.csv"

    if not path.exists():
        modality = "other"
        path = get_data_root() / "gpt4" / subspecialty / "pathologies" / modality / f"{subspecialty}_pathologies_{modality}.csv"

    return path


def get_pathologies(subspecialty: str, modality: str) -> list[str]:
    """Convenience function to return the candidate pathologies as a string formatted to be input to an LLM chain."""
    pathologies_file = create_pathologies_path(subspecialty, modality)
    loader = PathologyLoader(pathologies_file)

    return loader.pathologies


def get_pathologies_str(subspecialty: str, modality: str) -> str:
    """Convenience function to return the candidate pathologies as a string formatted to be input to an LLM chain."""
    pathologies_file = create_pathologies_path(subspecialty, modality)
    loader = PathologyLoader(pathologies_file)

    return loader.pathologies_str


def get_template(subspecialty: str, modality: str) -> str:
    """Loads a template from a text file."""
    template_path = create_template_path(subspecialty, modality)
    with open(template_path, "r") as f:
        template = f.read()

    return clean_string(template, lower=False)


def create_template_path(subspecialty: str, modality: str) -> Path:
    """Creates the path to the template file."""
    if modality is None:
        modality = "other"

    path = get_data_root() / "gpt4" / subspecialty / "templates" / modality / f"{subspecialty}_template_{modality}.txt"

    if not path.exists():
        modality = "other"
        path = get_data_root() / "gpt4" / subspecialty / "templates" / modality / f"{subspecialty}_template_{modality}.txt"

    return path


def get_impression(impression_path: str | Path) -> str:
    """Loads an impression from a text file."""
    with open(impression_path, "r") as f:
        impression = f.read()

    return clean_string(impression, lower=False)
