"""Generate text prompts for the ECOSTRESS spectral library (paper, Sec. III-C, Fig. 2).

Material name, type and class are read from the file header. Files without a
valid header are skipped.

    python tools/generate_prompts_ecostress.py \
        --input_root data/ecostress/ecospeclib-all --output_root data/ecostress/prompts
"""

import argparse
import os
import re

def is_valid_file(lines):
    """Check if 20th row contains 'Additional Information:' """
    if len(lines) < 20:
        return False
    return "Additional Information:" in lines[19]


def extract_metadata(lines):
    """Extract Name, Type, Class from first 3 rows."""
    try:
        name = lines[0].split("Name:")[1].strip()
        mtype = lines[1].split("Type:")[1].strip()
        mclass = lines[2].split("Class:")[1].strip()
        return name, mtype, mclass
    except Exception:
        return None, None, None


def clean_text(x: str) -> str:
    """Keep only letters and collapse spaces (same rule as USGS)."""
    x = x.lower()
    x = re.sub(r"[^a-z]", " ", x)
    x = re.sub(r"\s+", " ", x).strip()
    return x


def generate_ecostress_prompts(material_name: str,
                               material_type: str,
                               material_class: str):
    """
    Generate CLIP-style prompts for ECOStress spectra.

    Args:
        material_type  : e.g. 'manmade'
        material_class : e.g. 'Concrete'
        material_name  : e.g. 'Construction Concrete'

    Returns:
        list[str]  (multiple prompts for contrastive learning)
    """

    # ---- clean inputs ----
    m_type = clean_text(material_type)
    m_class = clean_text(material_class)
    m_name = clean_text(material_name)

    prompts = []

    # High-level prompts (align with USGS)
    prompts.append(f"a hyperspectral observation of {m_type} materials")
    prompts.append(f"a spectral signature of {m_type} materials")

    # Mid-level category prompts
    prompts.append(f"a hyperspectral observation of {m_class}")
    prompts.append(f"a spectral reflectance measurement of {m_class}")

    # Specific material prompts
    prompts.append(f"a hyperspectral signature of {m_name}")
    prompts.append(f"a spectral reflectance curve of {m_name}")

    # Hierarchical prompts (important!)
    prompts.append(f"a hyperspectral observation of {m_name} belonging to {m_type} materials")
    prompts.append(f"a satellite hyperspectral image of {m_name}")

    return prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_root", default="data/ecostress/ecospeclib-all")
    parser.add_argument("--output_root", default="data/ecostress/prompts")
    args = parser.parse_args()

    os.makedirs(args.output_root, exist_ok=True)
    processed = skipped = 0

    for filename in sorted(os.listdir(args.input_root)):
        if not filename.endswith(".txt"):
            continue

        with open(os.path.join(args.input_root, filename), "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()

        if not is_valid_file(lines):
            skipped += 1
            continue

        name, mtype, mclass = extract_metadata(lines)
        if name is None:
            skipped += 1
            continue

        prompts = generate_ecostress_prompts(name, mtype, mclass)

        output_path = os.path.join(args.output_root, filename.replace(".txt", "_prompts.txt"))
        with open(output_path, "w", encoding="utf-8") as f:
            for i, p in enumerate(prompts, 1):
                f.write(f"Prompt {i}:\n{p}\n\n")
        processed += 1

    print(f"Finished. Processed: {processed}, skipped: {skipped}")


if __name__ == "__main__":
    main()
