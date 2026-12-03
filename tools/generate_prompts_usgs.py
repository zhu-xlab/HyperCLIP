"""Generate text prompts for the USGS spectral library (paper, Sec. III-C, Fig. 2).

Material class comes from the chapter folder, the material name from the
record header of each spectrum file. One ``<file>_prompts.txt`` is written
per spectrum, mirroring the chapter folder structure.

    python tools/generate_prompts_usgs.py \
        --input_root data/usgs/ASCIIdata_splib07b_cvASD --output_root data/usgs/prompts
"""

import argparse
import os
import re

CLASS_TEMPLATES = [
    "a hyperspectral observation of {material_class}",
    "a spectral signature of {material_class}",
]


MATERIAL_TEMPLATES = [
    "a hyperspectral signature of {material}",
    "a spectral reflectance measurement of {material}",
]


HIERARCHY_TEMPLATES = [
    "a hyperspectral observation of {material} belonging to {material_class}",
    "a satellite hyperspectral image of {material}",
]


PHYSICS_TEMPLATES = [
    "a material with characteristic spectral reflectance of {material_class}",
]


def generate_usgs_prompts(material_class: str, material: str):
    """
    Generate CLIP-friendly prompts for USGS spectral sample.

    Returns:
        List[str]
    """

    prompts = []

    # Layer 1 — class anchor
    for template in CLASS_TEMPLATES:
        prompts.append(template.format(material_class=material_class))

    # Layer 2 — material specific
    if material != "":
        for template in MATERIAL_TEMPLATES:
            prompts.append(template.format(material=material))

    # Layer 3 — hierarchical prompts
    if material != "":
        for template in HIERARCHY_TEMPLATES:
            prompts.append(
                template.format(material=material, material_class=material_class)
            )

    # Layer 4 — physics-aware prompt
    for template in PHYSICS_TEMPLATES:
        prompts.append(template.format(material_class=material_class))

    return prompts


def clean_material_name(material_name: str) -> str:
    """
    Simplest cleaning rule:
    - keep only letters
    - replace everything else with space
    - collapse multiple spaces
    """

    # lowercase
    name = material_name.lower()

    # replace non-letters with space
    name = re.sub(r"[^a-z]", " ", name)

    # collapse multiple spaces
    name = re.sub(r"\s+", " ", name).strip()

    return name


CLASS_FIXES = {
    "ArtificialMaterials": "artificial materials",
    "SoilsAndMixtures": "soils",
    "OrganicCompounds": "organic materials",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_root", default="data/usgs/ASCIIdata_splib07b_cvASD")
    parser.add_argument("--output_root", default="data/usgs/prompts")
    args = parser.parse_args()

    input_root, output_root = args.input_root, args.output_root
    os.makedirs(output_root, exist_ok=True)

    chapter_dirs = sorted(
        d for d in os.listdir(input_root)
        if os.path.isdir(os.path.join(input_root, d)) and d.startswith("Chapter")
    )

    num_files = 0
    for chapter in chapter_dirs:
        chapter_path = os.path.join(input_root, chapter)

        for root, _, files in os.walk(chapter_path):
            output_dir = os.path.join(output_root, os.path.relpath(root, input_root))
            os.makedirs(output_dir, exist_ok=True)

            # material class from the folder name, e.g. "ChapterM_Minerals" -> "minerals"
            material_class = os.path.basename(root)[9:]
            material_class = CLASS_FIXES.get(material_class, material_class).lower()

            for file in sorted(files):
                if not file.endswith(".txt"):
                    continue

                filepath = os.path.join(root, file)
                with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                    first_line = f.readline().strip()

                # header looks like "splib07b Record=1234: <MaterialName> <...>"
                match = re.search(r"Record=\d+:\s*(.*)", first_line)
                if match is None:
                    raise ValueError(f"Cannot parse USGS header in file: {filepath}")

                material_name = clean_material_name(match.group(1).strip().split()[0])
                prompts = generate_usgs_prompts(material_class, material_name)

                with open(os.path.join(output_dir, file[:-4] + "_prompts.txt"), "w") as f:
                    for i, p in enumerate(prompts):
                        f.write(f"Prompt {i+1}: {p}\n")
                num_files += 1

    print(f"Prompt generation completed: {num_files} files.")


if __name__ == "__main__":
    main()
