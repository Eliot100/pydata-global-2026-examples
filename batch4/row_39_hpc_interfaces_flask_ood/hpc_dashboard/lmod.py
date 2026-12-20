"""Lmod spiderT.lua cache generator and parser.

Open OnDemand Flask apps cannot afford `module spider` per package
(talk: ~3 minutes, and threading is not viable under Passenger memory
limits). Lmod already writes a Lua table cache (`spiderT.lua`) that
lists every module family and version. Parsing that table is the
supported path; this module generates a realistic stand-in matching
Lmod's schema and parses it without a Lua VM.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

# Real scientific-Python / HPC / bioinformatics software that shows up
# on Cheaha-class clusters. Versions are representative public releases.
_BASE_MODULES: list[tuple[str, str, str, tuple[str, ...]]] = [
    ("python", "languages", "Python programming language", ("2.7.18", "3.8.18", "3.9.18", "3.10.14", "3.11.9", "3.12.4")),
    ("gcc", "compiler", "GNU Compiler Collection", ("8.5.0", "9.5.0", "11.4.0", "12.3.0", "13.2.0")),
    ("intel-oneapi", "compiler", "Intel oneAPI compilers and MKL", ("2023.2.0", "2024.1.0")),
    ("aocc", "compiler", "AMD Optimizing C/C++ Compiler", ("4.1.0", "4.2.0")),
    ("nvhpc", "compiler", "NVIDIA HPC SDK", ("23.11", "24.5")),
    ("openmpi", "mpi", "Open MPI", ("4.1.5", "4.1.6", "5.0.3")),
    ("mpich", "mpi", "MPICH", ("4.1.2", "4.2.1")),
    ("mvapich2", "mpi", "MVAPICH2", ("2.3.7", "3.0.0")),
    ("intel-mpi", "mpi", "Intel MPI Library", ("2021.10", "2021.12")),
    ("cuda", "gpu", "NVIDIA CUDA Toolkit", ("11.8.0", "12.1.1", "12.4.1")),
    ("cudnn", "gpu", "NVIDIA cuDNN", ("8.9.7", "9.1.1")),
    ("nccl", "gpu", "NVIDIA NCCL", ("2.18.5", "2.21.5")),
    ("ucx", "mpi", "Unified Communication X", ("1.15.0", "1.16.0")),
    ("hwloc", "tools", "Hardware Locality", ("2.9.3", "2.10.0")),
    ("cmake", "tools", "CMake build system", ("3.26.5", "3.28.3", "3.29.2")),
    ("git", "tools", "Git version control", ("2.42.0", "2.45.1")),
    ("singularity", "containers", "Singularity / Apptainer runtime", ("3.8.7", "3.11.5")),
    ("apptainer", "containers", "Apptainer container runtime", ("1.2.5", "1.3.2")),
    ("anaconda", "languages", "Anaconda Python distribution", ("2023.09", "2024.02")),
    ("miniconda", "languages", "Miniconda", ("23.10.0", "24.4.0")),
    ("r", "languages", "R statistical computing", ("4.2.3", "4.3.3", "4.4.0")),
    ("rstudio", "ide", "RStudio Server", ("2023.12.1", "2024.04.2")),
    ("julia", "languages", "Julia language", ("1.9.4", "1.10.3")),
    ("matlab", "languages", "MATLAB", ("R2023b", "R2024a")),
    ("jupyter", "ide", "JupyterLab / Notebook", ("4.0.9", "4.1.6")),
    ("numpy", "python", "NumPy", ("1.24.4", "1.26.4", "2.0.0")),
    ("scipy", "python", "SciPy", ("1.11.4", "1.13.1")),
    ("pandas", "python", "pandas", ("2.1.4", "2.2.2")),
    ("polars", "python", "Polars DataFrame library", ("0.20.31", "1.2.1")),
    ("scikit-learn", "python", "scikit-learn", ("1.3.2", "1.5.0")),
    ("pytorch", "python", "PyTorch", ("2.1.2", "2.3.0")),
    ("tensorflow", "python", "TensorFlow", ("2.14.1", "2.16.1")),
    ("jax", "python", "JAX", ("0.4.26", "0.4.28")),
    ("xarray", "python", "xarray", ("2024.3.0", "2024.6.0")),
    ("dask", "python", "Dask", ("2024.4.2", "2024.5.2")),
    ("spark", "bigdata", "Apache Spark", ("3.4.3", "3.5.1")),
    ("hadoop", "bigdata", "Apache Hadoop", ("3.3.6", "3.4.0")),
    ("matplotlib", "python", "Matplotlib", ("3.8.4", "3.9.0")),
    ("plotly", "python", "Plotly", ("5.20.0", "5.22.0")),
    ("nltk", "nlp", "Natural Language Toolkit", ("3.8.1",)),
    ("spacy", "nlp", "spaCy NLP", ("3.7.4", "3.7.5")),
    ("transformers", "nlp", "Hugging Face Transformers", ("4.40.2", "4.41.2")),
    ("pysam", "bio", "pysam / htslib Python bindings", ("0.22.0", "0.22.1")),
    ("biopython", "bio", "Biopython", ("1.83", "1.84")),
    ("scanpy", "bio", "Scanpy single-cell Python", ("1.10.1", "1.10.2")),
    ("hdf5", "io", "HDF5", ("1.12.3", "1.14.3")),
    ("netcdf", "io", "NetCDF", ("4.9.2", "4.9.3")),
    ("pnetcdf", "io", "Parallel NetCDF", ("1.12.3", "1.13.0")),
    ("fftw", "libs", "FFTW", ("3.3.10",)),
    ("openblas", "libs", "OpenBLAS", ("0.3.26", "0.3.27")),
    ("blis", "libs", "BLIS", ("0.9.0", "1.0.0")),
    ("mkl", "libs", "Intel Math Kernel Library", ("2023.2", "2024.1")),
    ("scalapack", "libs", "ScaLAPACK", ("2.2.0", "2.2.1")),
    ("petsc", "libs", "PETSc", ("3.20.5", "3.21.1")),
    ("trilinos", "libs", "Trilinos", ("14.4.0", "15.1.1")),
    ("hypre", "libs", "HYPRE", ("2.30.0", "2.31.0")),
    ("superlu", "libs", "SuperLU", ("6.0.1", "7.0.0")),
    ("metis", "libs", "METIS graph partitioner", ("5.1.0", "5.2.1")),
    ("parmetis", "libs", "ParMETIS", ("4.0.3",)),
    ("boost", "libs", "Boost C++ libraries", ("1.82.0", "1.84.0")),
    ("tbb", "libs", "oneTBB", ("2021.11", "2021.12")),
    ("blast-plus", "bio", "NCBI BLAST+", ("2.14.1", "2.15.0")),
    ("bwa", "bio", "Burrows-Wheeler Aligner", ("0.7.17", "0.7.18")),
    ("samtools", "bio", "samtools", ("1.19.2", "1.20")),
    ("bcftools", "bio", "bcftools", ("1.19", "1.20")),
    ("htslib", "bio", "htslib", ("1.19.1", "1.20")),
    ("gatk", "bio", "GATK", ("4.4.0.0", "4.5.0.0")),
    ("picard", "bio", "Picard toolkit", ("3.1.1", "3.2.0")),
    ("star", "bio", "STAR RNA-seq aligner", ("2.7.11a", "2.7.11b")),
    ("hisat2", "bio", "HISAT2", ("2.2.1",)),
    ("kallisto", "bio", "kallisto", ("0.50.1", "0.51.0")),
    ("salmon", "bio", "Salmon", ("1.10.2", "1.10.3")),
    ("bedtools", "bio", "bedtools", ("2.31.0", "2.31.1")),
    ("vcftools", "bio", "vcftools", ("0.1.16",)),
    ("plink", "bio", "PLINK", ("1.90b7", "2.00a")),
    ("minimap2", "bio", "minimap2", ("2.26", "2.28")),
    ("spades", "bio", "SPAdes assembler", ("3.15.5", "4.0.0")),
    ("canu", "bio", "Canu assembler", ("2.2", "2.3")),
    ("snakemake", "workflow", "Snakemake", ("7.32.4", "8.11.3")),
    ("nextflow", "workflow", "Nextflow", ("23.10.1", "24.04.2")),
    ("cromwell", "workflow", "Cromwell WDL engine", ("85", "86")),
    ("qiime2", "bio", "QIIME 2", ("2024.2", "2024.5")),
    ("cellranger", "bio", "10x Genomics Cell Ranger", ("7.2.0", "8.0.1")),
    ("seurat", "bio", "Seurat R toolkit", ("5.0.3", "5.1.0")),
    ("slurm", "scheduler", "Slurm workload manager client", ("23.02.7", "23.11.7")),
    ("lmod", "tools", "Lmod Environment Modules", ("8.7.37", "8.7.46")),
    ("ffmpeg", "tools", "FFmpeg", ("6.1.1", "7.0.1")),
    ("imagemagick", "tools", "ImageMagick", ("7.1.1",)),
    ("parallel", "tools", "GNU parallel", ("20240122", "20240522")),
    ("tmux", "tools", "tmux", ("3.4",)),
    ("vim", "tools", "Vim", ("9.1.0",)),
    ("emacs", "tools", "GNU Emacs", ("29.3", "29.4")),
    ("gdb", "tools", "GNU debugger", ("14.1", "14.2")),
    ("valgrind", "tools", "Valgrind", ("3.22.0", "3.23.0")),
    ("gromacs", "science", "GROMACS", ("2023.4", "2024.2")),
    ("lammps", "science", "LAMMPS", ("2023.08", "2024.02")),
    ("namd", "science", "NAMD", ("2.14", "3.0")),
    ("quantum-espresso", "science", "Quantum ESPRESSO", ("7.2", "7.3.1")),
    ("vasp", "science", "VASP", ("6.4.2",)),
    ("openfoam", "science", "OpenFOAM", ("2312", "2406")),
    ("wrf", "science", "Weather Research and Forecasting", ("4.5.2", "4.6.0")),
    ("gdal", "geo", "GDAL", ("3.8.4", "3.9.0")),
    ("proj", "geo", "PROJ", ("9.3.1", "9.4.1")),
    ("geos", "geo", "GEOS", ("3.12.1", "3.12.2")),
    ("qgis", "geo", "QGIS", ("3.34.6", "3.36.2")),
    ("node", "languages", "Node.js", ("18.20.2", "20.12.2")),
    ("go", "languages", "Go", ("1.21.9", "1.22.3")),
    ("rust", "languages", "Rust", ("1.77.2", "1.78.0")),
    ("java", "languages", "OpenJDK", ("11.0.22", "17.0.11", "21.0.3")),
    ("scala", "languages", "Scala", ("2.13.13", "3.4.1")),
    ("perl", "languages", "Perl", ("5.36.3", "5.38.2")),
    ("ruby", "languages", "Ruby", ("3.2.4", "3.3.1")),
    ("sqlite", "io", "SQLite", ("3.45.3", "3.46.0")),
    ("postgresql", "io", "PostgreSQL client", ("15.7", "16.3")),
    ("duckdb", "io", "DuckDB", ("0.10.2", "1.0.0")),
    ("arrow", "io", "Apache Arrow / PyArrow", ("15.0.2", "16.1.0")),
    ("zstd", "libs", "Zstandard", ("1.5.5", "1.5.6")),
    ("lz4", "libs", "lz4", ("1.9.4",)),
    ("snappy", "libs", "Snappy", ("1.1.10", "1.2.0")),
    ("openssl", "libs", "OpenSSL", ("3.1.5", "3.3.0")),
    ("curl", "tools", "curl", ("8.7.1", "8.8.0")),
    ("wget", "tools", "wget", ("1.21.4", "1.24.5")),
    ("htop", "tools", "htop", ("3.3.0",)),
    ("ncdu", "tools", "ncdu", ("2.4", "2.5")),
    ("rclone", "tools", "rclone", ("1.66.0", "1.67.0")),
    ("awscli", "tools", "AWS CLI", ("2.15.40", "2.16.4")),
    ("google-cloud-cli", "tools", "Google Cloud CLI", ("473.0.0", "478.0.0")),
    ("s5cmd", "tools", "s5cmd S3 client", ("2.2.2", "2.3.0")),
    ("boto3", "python", "boto3", ("1.34.103", "1.34.122")),
    ("flask", "python", "Flask", ("3.0.3", "3.1.0")),
    ("jinja2", "python", "Jinja2", ("3.1.4",)),
    ("fastapi", "python", "FastAPI", ("0.111.0", "0.111.1")),
    ("streamlit", "python", "Streamlit", ("1.34.0", "1.35.0")),
    ("gradio", "python", "Gradio", ("4.31.0", "4.36.0")),
    ("networkx", "python", "NetworkX", ("3.3",)),
    ("igraph", "python", "python-igraph", ("0.11.4", "0.11.5")),
    ("statsmodels", "python", "statsmodels", ("0.14.2",)),
    ("pymc", "python", "PyMC", ("5.15.0", "5.16.1")),
    ("arviz", "python", "ArviZ", ("0.18.0", "0.19.0")),
    ("numba", "python", "Numba", ("0.59.1", "0.60.0")),
    ("cython", "python", "Cython", ("3.0.10",)),
    ("rapids", "gpu", "RAPIDS cuDF / cuML", ("24.04", "24.06")),
    ("cupy", "gpu", "CuPy", ("13.1.0", "13.2.0")),
    ("openmm", "science", "OpenMM", ("8.1.1", "8.1.2")),
    ("rdkit", "science", "RDKit", ("2023.09.6", "2024.03.3")),
    ("ase", "science", "Atomic Simulation Environment", ("3.22.1", "3.23.0")),
    ("biopython-extras", "bio", "BioPython extras stack", ("1.84",)),
    ("multiqc", "bio", "MultiQC", ("1.21", "1.22")),
    ("fastqc", "bio", "FastQC", ("0.12.1",)),
    ("trimmomatic", "bio", "Trimmomatic", ("0.39",)),
    ("cutadapt", "bio", "Cutadapt", ("4.8", "4.9")),
    ("featurecounts", "bio", "featureCounts / Subread", ("2.0.6", "2.0.7")),
    ("deeptools", "bio", "deepTools", ("3.5.4", "3.5.5")),
    ("macs2", "bio", "MACS2", ("2.2.9.1",)),
    ("homer", "bio", "HOMER", ("4.11", "5.1")),
    ("meme", "bio", "MEME Suite", ("5.5.5", "5.5.6")),
    ("bowtie2", "bio", "Bowtie 2", ("2.5.3", "2.5.4")),
    ("bbmap", "bio", "BBMap", ("39.06", "39.08")),
    ("kraken2", "bio", "Kraken 2", ("2.1.3",)),
    ("bracken", "bio", "Bracken", ("2.9",)),
    ("metaphlan", "bio", "MetaPhlAn", ("4.1.0", "4.1.1")),
    ("humann", "bio", "HUMAnN", ("3.8", "3.9")),
    ("alphafold", "bio", "AlphaFold", ("2.3.2",)),
    ("colabfold", "bio", "ColabFold", ("1.5.5",)),
    ("openfold", "bio", "OpenFold", ("1.0.1",)),
    ("gatk4", "bio", "GATK4 bundled tools", ("4.5.0.0",)),
    ("snpeff", "bio", "SnpEff", ("5.2",)),
    ("vep", "bio", "Ensembl VEP", ("111", "112")),
    ("annovar", "bio", "ANNOVAR", ("2020-06-08",)),
    ("bcbio", "bio", "bcbio-nextgen", ("1.2.9",)),
    ("cromshell", "workflow", "cromshell", ("2.0.0",)),
    ("toil", "workflow", "Toil", ("6.1.0", "6.2.0")),
    ("cwltool", "workflow", "cwltool", ("3.1.20240508115720",)),
    ("wdl", "workflow", "miniWDL", ("1.11.1",)),
    ("terraform", "tools", "Terraform", ("1.7.5", "1.8.4")),
    ("ansible", "tools", "Ansible", ("9.5.1", "10.0.1")),
    ("easybuild", "tools", "EasyBuild", ("4.9.1", "4.9.2")),
    ("spack", "tools", "Spack", ("0.21.2", "0.22.0")),
    ("environment-modules", "tools", "TCL Environment Modules", ("5.3.1", "5.4.0")),
    ("charliecloud", "containers", "Charliecloud", ("0.37", "0.38")),
    ("podman", "containers", "Podman", ("4.9.4", "5.0.3")),
    ("udocker", "containers", "udocker", ("1.3.13", "1.3.17")),
    ("nvidia-container-toolkit", "gpu", "NVIDIA container toolkit", ("1.15.0", "1.16.0")),
    ("ncview", "science", "ncview NetCDF viewer", ("2.1.9",)),
    ("nco", "science", "NetCDF Operators", ("5.2.4", "5.2.6")),
    ("cdo", "science", "Climate Data Operators", ("2.4.0", "2.4.1")),
    ("ncl", "science", "NCAR Command Language", ("6.6.2",)),
    ("ferret", "science", "Ferret", ("7.6.3",)),
    ("grace", "science", "Grace / xmgrace", ("5.1.25",)),
    ("gnuplot", "tools", "gnuplot", ("5.4.10", "6.0.0")),
    ("texlive", "tools", "TeX Live", ("2023", "2024")),
    ("pandoc", "tools", "Pandoc", ("3.1.13", "3.2")),
    ("quarto", "tools", "Quarto", ("1.4.553", "1.5.45")),
    ("graphviz", "tools", "Graphviz", ("9.0.0", "11.0.0")),
]


def lua_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _pV(version: str) -> str:
    parts = []
    for tok in re.split(r"[^0-9]+", version):
        if tok.isdigit():
            parts.append(f"{int(tok):09d}")
    if not parts:
        return version
    return ".".join(parts) + ".*zfinal"


def expand_catalog(n_modules: int = 400) -> list[dict[str, str]]:
    """Return exactly n_modules Lmod fileT entries (family/version pairs)."""
    out: list[dict[str, str]] = []
    for family, category, description, versions in _BASE_MODULES:
        for ver in versions:
            out.append(
                {
                    "family": family,
                    "Version": ver,
                    "fullName": f"{family}/{ver}",
                    "Category": category,
                    "Description": description,
                }
            )
            if len(out) >= n_modules:
                return out[:n_modules]
    i = 0
    while len(out) < n_modules:
        fam = f"sci-pkg{i:03d}"
        ver = "1.0.0"
        out.append(
            {
                "family": fam,
                "Version": ver,
                "fullName": f"{fam}/{ver}",
                "Category": "misc",
                "Description": f"Stand-in scientific package {fam}",
            }
        )
        i += 1
    return out[:n_modules]


def write_spider_t_lua(
    path: Path,
    n_modules: int = 400,
    mpath: str = "/cm/shared/modulefiles",
) -> list[dict[str, str]]:
    """Write a realistic Lmod spiderT.lua cache and return the catalog."""
    catalog = expand_catalog(n_modules)
    families: dict[str, list[dict[str, str]]] = {}
    for rec in catalog:
        families.setdefault(rec["family"], []).append(rec)

    chunks: list[str] = [
        "-- Lmod spiderT.lua cache stand-in for this box (no Lmod daemon).",
        "-- Schema matches Lmod: spiderT[mpath][family].fileT[fullName] = {Version, whatis, ...}",
        "-- Generated from real scientific Python / HPC / bioinformatics module metadata.",
        "spiderT = {",
        f'  ["{lua_escape(mpath)}"] = {{',
    ]
    for family, recs in families.items():
        default = recs[-1]["fullName"]
        chunks.append(f'    ["{lua_escape(family)}"] = {{')
        chunks.append(f'      defaultT = {{ ["{lua_escape(default)}"] = 1 }},')
        chunks.append("      fileT = {")
        for rec in recs:
            full = rec["fullName"]
            ver = rec["Version"]
            cat = rec["Category"]
            desc = rec["Description"]
            pv = _pV(ver)
            mod_path = f"{mpath}/{family}/{ver}.lua"
            chunks.append(f'        ["{lua_escape(full)}"] = {{')
            chunks.append(f'          Version = "{lua_escape(ver)}",')
            chunks.append(f'          fullName = "{lua_escape(full)}",')
            chunks.append(f'          pV = "{lua_escape(pv)}",')
            chunks.append(f'          wV = "{lua_escape(pv)}",')
            chunks.append(f'          path = "{lua_escape(mod_path)}",')
            chunks.append(f'          Category = "{lua_escape(cat)}",')
            chunks.append(f'          Description = "{lua_escape(desc)}",')
            chunks.append("          whatis = {")
            chunks.append(f'            "Name: {lua_escape(family)}",')
            chunks.append(f'            "Version: {lua_escape(ver)}",')
            chunks.append(f'            "Category: {lua_escape(cat)}",')
            chunks.append(f'            "Description: {lua_escape(desc)}",')
            chunks.append("          },")
            chunks.append(f'          help = [[{family} {ver}]],')
            chunks.append("          propT = { arch = { x86_64 = 1 } },")
            chunks.append("        },")
        chunks.append("      },")
        chunks.append("      dirA = {},")
        chunks.append("    },")
    chunks.append("  },")
    chunks.append("}")
    chunks.append("mpathMapT = {}")
    chunks.append("")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(chunks), encoding="utf-8")
    return catalog


# ---------------------------------------------------------------------------
# Minimal Lua table parser (assignments of nested tables / strings / numbers)
# ---------------------------------------------------------------------------

class LuaParseError(ValueError):
    pass


class _LuaParser:
    def __init__(self, src: str) -> None:
        self.src = src
        self.n = len(src)
        self.i = 0

    def peek(self) -> str:
        return self.src[self.i] if self.i < self.n else ""

    def skip(self) -> None:
        s, n = self.src, self.n
        i = self.i
        while i < n:
            c = s[i]
            if c in " \t\r\n":
                i += 1
                continue
            if c == "-" and i + 1 < n and s[i + 1] == "-":
                if i + 3 < n and s[i + 2] == "[" and s[i + 3] == "[":
                    end = s.find("]]", i + 4)
                    i = n if end < 0 else end + 2
                else:
                    end = s.find("\n", i + 2)
                    i = n if end < 0 else end + 1
                continue
            break
        self.i = i

    def expect(self, ch: str) -> None:
        self.skip()
        if self.peek() != ch:
            raise LuaParseError(f"expected {ch!r} at {self.i}, got {self.peek()!r}")
        self.i += 1

    def parse_ident(self) -> str:
        self.skip()
        s, n, i = self.src, self.n, self.i
        if i >= n or not (s[i].isalpha() or s[i] == "_"):
            raise LuaParseError(f"expected identifier at {i}")
        j = i + 1
        while j < n and (s[j].isalnum() or s[j] == "_"):
            j += 1
        self.i = j
        return s[i:j]

    def parse_string(self) -> str:
        self.skip()
        s, n, i = self.src, self.n, self.i
        quote = s[i]
        if quote not in "'\"":
            raise LuaParseError("expected string")
        i += 1
        out: list[str] = []
        while i < n:
            c = s[i]
            if c == "\\":
                if i + 1 >= n:
                    raise LuaParseError("unterminated escape")
                nxt = s[i + 1]
                mapping = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "'": "'"}
                out.append(mapping.get(nxt, nxt))
                i += 2
                continue
            if c == quote:
                self.i = i + 1
                return "".join(out)
            out.append(c)
            i += 1
        raise LuaParseError("unterminated string")

    def parse_long_string(self) -> str:
        self.skip()
        s, n, i = self.src, self.n, self.i
        if i + 1 >= n or s[i : i + 2] != "[[":
            raise LuaParseError("expected [[")
        end = s.find("]]", i + 2)
        if end < 0:
            raise LuaParseError("unterminated [[ string")
        self.i = end + 2
        return s[i + 2 : end]

    def parse_number(self) -> int | float:
        self.skip()
        s, n, i = self.src, self.n, self.i
        j = i
        if j < n and s[j] in "+-":
            j += 1
        while j < n and (s[j].isdigit() or s[j] in ".eE+-"):
            j += 1
        tok = s[i:j]
        self.i = j
        if any(c in tok for c in ".eE"):
            return float(tok)
        return int(tok)

    def parse_value(self) -> Any:
        self.skip()
        c = self.peek()
        if c == "{":
            return self.parse_table()
        if c in "'\"":
            return self.parse_string()
        if c == "[" and self.i + 1 < self.n and self.src[self.i + 1] == "[":
            return self.parse_long_string()
        if c.isdigit() or c in "+-" or (c == "." and self.i + 1 < self.n and self.src[self.i + 1].isdigit()):
            return self.parse_number()
        ident = self.parse_ident()
        if ident == "true":
            return True
        if ident == "false":
            return False
        if ident == "nil":
            return None
        return ident

    def parse_key(self) -> Any:
        self.skip()
        c = self.peek()
        if c == "[":
            # [ "key" ] or [ 1 ] or [[long]] — distinguish long string
            if self.i + 1 < self.n and self.src[self.i + 1] == "[":
                return self.parse_long_string()
            self.i += 1
            key = self.parse_value()
            self.expect("]")
            return key
        return self.parse_ident()

    def parse_table(self) -> dict[Any, Any] | list[Any]:
        self.expect("{")
        mapping: dict[Any, Any] = {}
        array: list[Any] = []
        array_i = 1
        is_arrayish = True
        while True:
            self.skip()
            if self.peek() == "}":
                self.i += 1
                break
            # Look ahead: key = value  OR  value
            save = self.i
            is_kv = False
            try:
                key = self.parse_key()
                self.skip()
                if self.peek() == "=":
                    self.i += 1
                    val = self.parse_value()
                    mapping[key] = val
                    is_kv = True
                    if not (isinstance(key, int) and key == len(array) + 1):
                        is_arrayish = False
                    else:
                        array.append(val)
                else:
                    self.i = save
            except LuaParseError:
                self.i = save

            if not is_kv:
                val = self.parse_value()
                mapping[array_i] = val
                array.append(val)
                array_i += 1

            self.skip()
            if self.peek() == ",":
                self.i += 1
                continue
            if self.peek() == "}":
                self.i += 1
                break
            raise LuaParseError(f"expected ',' or '}}' at {self.i}")

        if is_arrayish and array and len(array) == len(mapping):
            return array
        return mapping

    def parse_assignments(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        self.skip()
        while self.i < self.n:
            self.skip()
            if self.i >= self.n:
                break
            name = self.parse_ident()
            self.skip()
            self.expect("=")
            out[name] = self.parse_value()
            self.skip()
            if self.peek() == ";":
                self.i += 1
        return out


def parse_spider_t_lua(path: Path | str) -> dict[str, Any]:
    src = Path(path).read_text(encoding="utf-8")
    return _LuaParser(src).parse_assignments()


def extract_modules(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    spider = parsed.get("spiderT", parsed)
    modules: list[dict[str, Any]] = []
    if not isinstance(spider, dict):
        return modules
    for mpath, families in spider.items():
        if not isinstance(families, dict):
            continue
        for family, body in families.items():
            if not isinstance(body, dict):
                continue
            file_t = body.get("fileT") or {}
            if not isinstance(file_t, dict):
                continue
            default_t = body.get("defaultT") or {}
            default_name = None
            if isinstance(default_t, dict) and default_t:
                default_name = next(iter(default_t.keys()))
            for full_name, meta in file_t.items():
                if not isinstance(meta, dict):
                    meta = {}
                whatis = meta.get("whatis") or []
                if isinstance(whatis, dict):
                    whatis = [whatis[k] for k in sorted(whatis, key=lambda x: (isinstance(x, int), x))]
                modules.append(
                    {
                        "family": str(family),
                        "fullName": str(full_name),
                        "Version": str(meta.get("Version", "")),
                        "path": str(meta.get("path", "")),
                        "Category": str(meta.get("Category", "")),
                        "Description": str(meta.get("Description", "")),
                        "whatis": list(whatis) if isinstance(whatis, list) else [],
                        "help": str(meta.get("help", "")),
                        "load_cmd": f"module load {full_name}",
                        "mpath": str(mpath),
                        "is_default": full_name == default_name,
                    }
                )
    modules.sort(key=lambda m: (m["family"].lower(), m["Version"]))
    return modules


def search_modules(modules: list[dict[str, Any]], q: str) -> list[dict[str, Any]]:
    q = (q or "").strip().lower()
    if not q:
        return modules
    hits = []
    for m in modules:
        blob = " ".join(
            [
                m.get("family", ""),
                m.get("fullName", ""),
                m.get("Category", ""),
                m.get("Description", ""),
            ]
        ).lower()
        if q in blob:
            hits.append(m)
    return hits
