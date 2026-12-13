from typing import Annotated

import numpy
from numpy.typing import NDArray

import raisimpy


def worldToEnu(reference: raisimpy.GeodeticReference, vector: Annotated[NDArray[numpy.float64], dict(order='C')]) -> Annotated[NDArray[numpy.float64], dict(order='C')]: ...

def worldToGeodetic(reference: raisimpy.GeodeticReference, position: Annotated[NDArray[numpy.float64], dict(order='C')]) -> raisimpy.GeodeticPosition: ...

def geodeticToWorld(reference: raisimpy.GeodeticReference, position: raisimpy.GeodeticPosition) -> Annotated[NDArray[numpy.float64], dict(order='C')]: ...
