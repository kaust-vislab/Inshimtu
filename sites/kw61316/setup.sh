~/packages/cmake-3.28.1-linux-x86_64/bin/cmake \
    -Dcatalyst_DIR=${PARAVIEW_INSTALL}/lib/cmake/catalyst-2.0 \
    -DVTK_DIR=${PARAVIEW_INSTALL}/lib/cmake/paraview-5.13/vtk  \
    -DBOOST_ROOT=${BOOST_ROOT} \
    -DBoost_NO_BOOST_CMAKE=TRUE \
    -DBoost_NO_SYSTEM_PATHS=TRUE \
    -DCMAKE_BUILD_TYPE=DEBUG \
    ../
