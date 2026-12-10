module purge
module load miniforge3/25.11.0
module load meson/1.2.2-gcc-12.2.0 ninja/1.11.1-gcc-12.2.0 patchelf/0.18.0-gcc-12.2.0
export HWLOC_HIDE_ERRORS=2 # for sh/bash etc or setenv HWLOC_HIDE_ERRORS 2 for csh/tcsh
