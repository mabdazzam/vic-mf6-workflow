FROM vic-mf6:regional-hpc-20261012
USER root
COPY context/vic /opt/shale/src/vic
COPY context/vicmf6 /opt/shale/python/vicmf6
COPY context/source_fingerprints.json /opt/shale/source_fingerprints.json
COPY context/groundwater-supply.patch /opt/shale/groundwater-supply.patch
RUN mkdir -p /opt/shale/bin /opt/shale/lib \
    && cp /opt/regional/bin/mf6 /opt/shale/bin/mf6 \
    && cp /opt/regional/lib/libmf6.so /opt/shale/lib/libmf6.so \
    && make -C /opt/shale/src/vic/drivers/image model -j 2 \
       GIT_VERSION=shale-supply-fingerprinted HOSTNAME=shale-container USER=vicmf6 LOG_LVL=30 \
    && install -m 0755 /opt/shale/src/vic/drivers/image/vic_image.exe /opt/shale/bin/vic_image.exe \
    && find /opt/shale/src/vic -name '*.o' -delete
RUN python -m pip install --no-cache-dir geopandas==1.1.1 pyogrio==0.13.0
ENV PYTHONPATH=/opt/shale/python \
    VICMF6_MF6_LIBRARY=/opt/shale/lib/libmf6.so \
    VICMF6_VIC_EXECUTABLE=/opt/shale/bin/vic_image.exe \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
RUN python -c "import geopandas,pyproj,shapely,flopy,netCDF4,numpy,pandas,scipy,pyemu,xmipy,mpi4py; import vicmf6.mf6"
USER vicmf6
