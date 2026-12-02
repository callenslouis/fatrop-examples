
FROM python:3.11-slim

# System dependencies
RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    cmake \
    gfortran \
    python3-dev \
    libblas-dev \
    liblapack-dev \
    pkg-config \
    swig \
    libeigen3-dev \
    ffmpeg \
    python3-tk \
    && rm -rf /var/lib/apt/lists/*

# Build and install BLASFEO
# Pinned to the commit of the randomized benchmark (fatrop Dockerfile): fatrop's LU and trsm kernels reproduce the
# rounding of this build bit for bit (checked with the probes in fatrop's
# unittest/implicit/claude_investigation/cpopt, TARGET=X64_AUTOMATIC). Much newer BLASFEO also changed the
# blasfeo_drowpe/dcolpe signatures, which breaks fatrop.
ARG BLASFEO_COMMIT=fb39d77a8c2d87805d38d41635a1402b5bcb9e18
RUN git clone https://github.com/giaf/blasfeo.git && \
    git -C blasfeo checkout ${BLASFEO_COMMIT}
RUN mkdir blasfeo/build && cd blasfeo/build && \
    cmake .. \
    -DTARGET=X64_AUTOMATIC \
    -DCMAKE_INSTALL_PREFIX=/usr/local \
    -DCMAKE_BUILD_TYPE=Release && \
    make -j$(nproc) && make install

# Build and install FATROP
# RUN git clone https://github.com/meco-group/fatrop.git
# RUN mkdir fatrop/build && cd fatrop/build && \
#     cmake .. \
#     -DCMAKE_INSTALL_PREFIX=/usr/local \
#     -DCMAKE_BUILD_TYPE=Release && \
#     make -j$(nproc) && make install
# Branch implicit-recursion-overhead: the optimized complete-pivoting LU kernel and trsm replicas (commit 76d0a50; same
# algorithms and bit-identical results as fatropv1-implicit, which was used for the thesis tables of 6 November).
# Commit 7418a10 (1 December 2026) adds the lower block-triangular implicit recursion, J_k = [D 0; Phi -I].
# Commit ececf16 (2 December 2026) adds the reuse of the implicit preprocessing for inertia-correction retries and
# the C-interface options linsol_implicit_phi_dl_route / linsol_implicit_reuse_preprocessing (both default true).
# Pinned to a commit so the build is reproducible; to use another version, pass
# --build-arg FATROP_REF=<commit> (a branch name works too, but then add --no-cache to get its newest head).
ARG FATROP_REF=ececf160547794c3ac9470970a93b61c1fe997ff
RUN git clone https://github.com/callenslouis/fatrop.git && \
    git -C fatrop checkout ${FATROP_REF} && \
    git -C fatrop log -1 --format="fatrop at %h: %s"
RUN mkdir fatrop/build && cd fatrop/build && \
    cmake .. \
    -DBUILD_TESTS=OFF \
    -DCMAKE_INSTALL_PREFIX=/usr/local \
    -DCMAKE_BUILD_TYPE=Release && \
    make -j$(nproc) && make install

# Clone CasADi
RUN git clone https://github.com/casadi/casadi.git

WORKDIR /casadi

# (Optional) checkout the nightly-fatropv1 commit/tag
# Replace with the actual tag or commit hash if needed
RUN git checkout nightly-fatropv1 || true

# Support for implicit dynamics (Fatrop problem_type implicit_ocp_type)
COPY patches/casadi.patch /tmp/casadi.patch
RUN git apply /tmp/casadi.patch

# Create build directory
RUN mkdir build
WORKDIR /casadi/build

# Configure build
RUN cmake .. \
    -DWITH_PYTHON=ON \
    -DWITH_PYTHON3=ON \
    -DWITH_FATROP=ON \
    -DWITH_BUILD_FATROP=OFF \
    -DWITH_BUILD_REQUIRED=ON \
    -DCMAKE_BUILD_TYPE=Release

# Compile
RUN make -j$(nproc)

# Install Python bindings
RUN make install

# Make sure Python can find it
WORKDIR /
RUN pip install matplotlib numpy scipy pyyaml --break-system-packages