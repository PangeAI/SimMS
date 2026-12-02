from .CudaCosineGreedy import _GreedySimilarity


class CudaModifiedCosineGreedy(_GreedySimilarity):
    """matchms modified greedy cosine using direct and precursor-shifted candidates."""

    modified = True


CudaModifiedCosine = CudaModifiedCosineGreedy
