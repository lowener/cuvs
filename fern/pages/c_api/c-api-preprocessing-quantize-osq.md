---
slug: api-reference/c-api-preprocessing-quantize-osq
---

# OSQ

_Source header: `cuvs/preprocessing/quantize/osq.h`_

## C API for Optimized Scalar Quantizer datasets

<a id="cuvsosqcodelayout-t"></a>
### cuvsOsqCodeLayout_t

Storage layout of OSQ quantized component codes in each dataset row.

```c
typedef enum {
  CUVS_OSQ_CODE_LAYOUT_PACKED_1B = 0,
  CUVS_OSQ_CODE_LAYOUT_TRANSPOSED_2B,
  CUVS_OSQ_CODE_LAYOUT_TRANSPOSED_4B,
  CUVS_OSQ_CODE_LAYOUT_PACKED_4B,
  CUVS_OSQ_CODE_LAYOUT_PACKED_7B,
  CUVS_OSQ_CODE_LAYOUT_PACKED_8B
} cuvsOsqCodeLayout_t;
```

**Values**

| Name | Value | Description |
| --- | --- | --- |
| `CUVS_OSQ_CODE_LAYOUT_PACKED_1B` | `0` | Each dimension is quantized to a single bit and packed into bytes. Reflects Lucene's OptimizedScalarQuantizer.packAsBinary. |
| `CUVS_OSQ_CODE_LAYOUT_TRANSPOSED_2B` | `` | Each dimension is quantized to 2 bits, stored as 2 bitplanes. Reflects Lucene's OptimizedScalarQuantizer.transposeDibit. SIMT popc path only (paired with a transposed_4b or packed_1b operand); |
| `CUVS_OSQ_CODE_LAYOUT_TRANSPOSED_4B` | `` | Each dimension is quantized to 4 bits, optimized for bitwise operations. Reflects Lucene's OptimizedScalarQuantizer.transposeHalfByte. the first bit of every dimension is in the first set dimensions bits, or (dimensions/8) bytes. The second, third, and fourth bits are in the second, third, and fourth set of dimensions bits, respectively. Format used for queries. |
| `CUVS_OSQ_CODE_LAYOUT_PACKED_4B` | `` | Each dimension is quantized to 4 bits, two values are packed into each output byte. |
| `CUVS_OSQ_CODE_LAYOUT_PACKED_7B` | `` | Each dimension is quantized to 7 bits and treated as a signed value. |
| `CUVS_OSQ_CODE_LAYOUT_PACKED_8B` | `` | Each dimension is quantized to 8 bits and treated as an unsigned value. |

<a id="cuvsosqquantizer"></a>
### cuvsOsqQuantizer

Optimized Scalar Quantizer (OSQ) is a vector-quantization approach used in Apache Lucene and Elasticsearch. It builds on ideas introduced in RaBitQ ([Gao and Long](https://arxiv.org/pdf/2405.12497), [Gao et al.](https://arxiv.org/pdf/2409.09913)): residual codes around a centroid, corrective factors, and efficient bitwise comparison of codes at different bit widths. Lucene implements this as `OptimizedScalarQuantizer` with packed and bit-plane layouts.

OSQ in cuVS is designed to be compatible with the Lucene/Elasticsearch dataset: a single shared centroid, no random rotation, and OSQ codes.

RaBitQ and OSQ in cuVS both compress centroid-relative vectors to low-bit codes and retain additional per-vector information so search is better than naïve sign-bit comparison. They differ in transformation and scale representation. RaBitQ commonly separates residual magnitude from direction, then applies a random orthogonal rotation before binary coding; OSQ uses per-vector scalar intervals to interpret the compressed residual codes.

```c
typedef struct cuvsOsqQuantizer {
  uintptr_t addr;
  DLDataType dtype;
  bool is_owning;
} cuvsOsqQuantizer;
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `addr` | `uintptr_t` |  |
| `dtype` | `DLDataType` |  |
| `is_owning` | `bool` |  |

<a id="cuvsosqquantizercreateview"></a>
### cuvsOsqQuantizerCreateView

Create an OSQ quantizer view from caller-owned device tensors.

```c
cuvsError_t cuvsOsqQuantizerCreateView(
DLManagedTensor* codes,
DLManagedTensor* lower_intervals,
DLManagedTensor* upper_intervals,
DLManagedTensor* additional_corrections,
DLManagedTensor* quantized_component_sums,
DLManagedTensor* centroid,
DLManagedTensor* dequant_delta,
DLManagedTensor* dequant_sum_delta,
DLManagedTensor* row_norm,
cuvsOsqCodeLayout_t layout,
cuvsDistanceType metric,
float centroid_norm_sq,
cuvsOsqQuantizer_t* quantizer);
```

Tensors are not copied and must remain valid while a derived dataset is in use. `centroid_norm_sq` is copied to device memory owned by the quantizer handle, and datasets and indexes derived from the handle refer to that copy. The handle must therefore not be destroyed while any dataset or index derived from it is in use.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `codes` | in | `DLManagedTensor*` | uint8 device matrix containing encoded rows |
| `lower_intervals` | in | `DLManagedTensor*` | float32 device vector with one lower interval per row |
| `upper_intervals` | in | `DLManagedTensor*` | float32 device vector with one upper interval per row |
| `additional_corrections` | in | `DLManagedTensor*` | float32 device vector with one correction per row |
| `quantized_component_sums` | in | `DLManagedTensor*` | int32 device vector with one component sum per row |
| `centroid` | in | `DLManagedTensor*` | device vector containing the dataset centroid |
| `dequant_delta` | in | `DLManagedTensor*` | float32 device vector with one dequantization delta per row |
| `dequant_sum_delta` | in | `DLManagedTensor*` | float32 device vector with one delta-times-sum value per row |
| `row_norm` | in | `DLManagedTensor*` | float32 device vector with one original-space squared norm per row |
| `layout` | in | [`cuvsOsqCodeLayout_t`](/api-reference/c-api-preprocessing-quantize-osq#cuvsosqcodelayout-t) | encoded code layout |
| `metric` | in | [`cuvsDistanceType`](/api-reference/c-api-distance-distance#cuvsdistancetype) | distance metric associated with the encoded dataset |
| `centroid_norm_sq` | in | `float` | squared norm of the centroid |
| `quantizer` | out | [`cuvsOsqQuantizer_t*`](/api-reference/c-api-preprocessing-quantize-osq#cuvsosqquantizer) | newly allocated non-owning quantizer handle |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsosqquantizerdestroy"></a>
### cuvsOsqQuantizerDestroy

Destroy an OSQ quantizer without destroying its caller-owned tensors.

```c
cuvsError_t cuvsOsqQuantizerDestroy(cuvsOsqQuantizer_t quantizer);
```

Frees the quantizer's device copy of `centroid_norm_sq`. Datasets and indexes derived from the quantizer must be destroyed first.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `quantizer` | in | [`cuvsOsqQuantizer_t`](/api-reference/c-api-preprocessing-quantize-osq#cuvsosqquantizer) | quantizer handle to destroy |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsdatasetmakeosqview"></a>
### cuvsDatasetMakeOsqView

Create a non-owning device OSQ dataset view.

```c
cuvsError_t cuvsDatasetMakeOsqView(cuvsResources_t res,
cuvsOsqQuantizer_t* quantizers,
size_t num_quantizers,
cuvsDataset_t* dataset);
```

Accepts one symmetric quantizer or two compatible asymmetric quantizers. Both asymmetric quantizers must encode the same rows, in the same order, against the same centroid. The dataset, and any index built from it, refers to the quantizers' data, so the quantizer handles must outlive them.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuVS resources |
| `quantizers` | in | [`cuvsOsqQuantizer_t*`](/api-reference/c-api-preprocessing-quantize-osq#cuvsosqquantizer) | array containing one or two OSQ quantizer handles |
| `num_quantizers` | in | `size_t` | number of elements in `quantizers` |
| `dataset` | out | `cuvsDataset_t*` | newly allocated non-owning OSQ dataset handle |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsosqquantizerparams"></a>
### cuvsOsqQuantizerParams

Parameters for encoding a dataset with `cuvsOsqQuantizerTransform`.

```c
struct cuvsOsqQuantizerParams {
  cuvsOsqCodeLayout_t layout;
  cuvsDistanceType metric;
  float lambda;
  int iters;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `layout` | [`cuvsOsqCodeLayout_t`](/api-reference/c-api-preprocessing-quantize-osq#cuvsosqcodelayout-t) | Code layout of the encoded rows. |
| `metric` | [`cuvsDistanceType`](/api-reference/c-api-distance-distance#cuvsdistancetype) | Selects the per-row additional correction: \|\|x - c\|\|^2 for L2, x.c otherwise. |
| `lambda` | `float` | Relative interval weight of the quantization error against the norm-preserving term of the loss. |
| `iters` | `int` | Coordinate descent iterations per row. |

<a id="cuvsosqquantizerparamscreate"></a>
### cuvsOsqQuantizerParamsCreate

Allocate OSQ quantizer params, and populate with default values

```c
cuvsError_t cuvsOsqQuantizerParamsCreate(cuvsOsqQuantizerParams_t* params);
```

Defaults: `CUVS_OSQ_CODE_LAYOUT_PACKED_1B`, `L2Expanded`, `lambda` 0.1 and 5 `iters`.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | out | [`cuvsOsqQuantizerParams_t*`](/api-reference/c-api-preprocessing-quantize-osq#cuvsosqquantizerparams) | cuvsOsqQuantizerParams_t to allocate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsosqquantizerparamsdestroy"></a>
### cuvsOsqQuantizerParamsDestroy

De-allocate OSQ quantizer params

```c
cuvsError_t cuvsOsqQuantizerParamsDestroy(cuvsOsqQuantizerParams_t params);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | in | [`cuvsOsqQuantizerParams_t`](/api-reference/c-api-preprocessing-quantize-osq#cuvsosqquantizerparams) | cuvsOsqQuantizerParams_t to de-allocate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsosqquantizerbuild"></a>
### cuvsOsqQuantizerBuild

Build an OSQ quantizer from a dataset: computes the centroid shared by every row.

```c
cuvsError_t cuvsOsqQuantizerBuild(cuvsResources_t res,
DLManagedTensor* dataset,
cuvsOsqQuantizer_t* quantizer);
```

The returned handle owns the centroid and its squared norm, and only serves to encode datasets with `cuvsOsqQuantizerTransform`: it holds no encoded rows, so `cuvsDatasetMakeOsqView` rejects it. Destroy it with `cuvsOsqQuantizerDestroy`.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuVS resources |
| `dataset` | in | `DLManagedTensor*` | float32 row-major device matrix |
| `quantizer` | out | [`cuvsOsqQuantizer_t*`](/api-reference/c-api-preprocessing-quantize-osq#cuvsosqquantizer) | newly allocated owning quantizer handle |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsosqquantizertransform"></a>
### cuvsOsqQuantizerTransform

Encode a dataset against the centroid of an OSQ quantizer into an owning OSQ dataset.

```c
cuvsError_t cuvsOsqQuantizerTransform(cuvsResources_t res,
cuvsOsqQuantizerParams_t params,
cuvsOsqQuantizer_t quantizer,
DLManagedTensor* in_dataset,
cuvsDataset_t* osq_dataset);
```

The dataset holds the rows encoded in `params->layout` and its own copy of the centroid, so it does not depend on `quantizer` or `dataset` once returned. `quantizer` is either built by `cuvsOsqQuantizerBuild`, or a float32 view from `cuvsOsqQuantizerCreateView`, whose centroid is then reused. Destroy the result with `cuvsDatasetDestroy`.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuVS resources |
| `params` | in | [`cuvsOsqQuantizerParams_t`](/api-reference/c-api-preprocessing-quantize-osq#cuvsosqquantizerparams) | encoding parameters |
| `quantizer` | in | [`cuvsOsqQuantizer_t`](/api-reference/c-api-preprocessing-quantize-osq#cuvsosqquantizer) | OSQ quantizer whose centroid the rows are encoded against |
| `in_dataset` | in | `DLManagedTensor*` | float32 row-major device matrix with the quantizer's dimension |
| `osq_dataset` | out | `cuvsDataset_t*` | newly allocated owning `CUVS_DATASET_LAYOUT_OSQ` device dataset handle |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)
