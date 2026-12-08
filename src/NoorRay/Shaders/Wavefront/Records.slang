import NoorRHI;
__exported import SceneRecords;
#include "NoorRay/Shaders/Wavefront/WavefrontRecords.h"

//! A view of a record buffer as smaller elements: a field store through Ptr<T> loads and stores the whole element, a store through a view the field alone.
Ptr<U> recordView<U, T>(Ptr<T> records) {
    Ptr<U> view;
    view.low = records.low;
    view.high = records.high;
    return view;
}

//! The 16-byte rows of a RestirReconnection.
static const uint restirRowFirstHit = 0u;
static const uint restirRowSecondHit = 1u;
static const uint restirRowPixel = 2u;
static const uint restirRowIrradiance = 3u;
static const uint restirRowMeta = 4u;
static const uint restirRowLight = 5u;
static const uint restirRowLens = 6u;
static const uint restirRows = 7u;

float4 restirRow(Ptr<RestirReconnection> records, uint pixel, uint row) { return recordView<float4>(records)[pixel * restirRows + row]; }
void setRestirRow(Ptr<RestirReconnection> records, uint pixel, uint row, float4 value) { recordView<float4>(records)[pixel * restirRows + row] = value; }
void setRestirRow(Ptr<RestirReconnection> records, uint pixel, uint row, uint4 value) { recordView<uint4>(records)[pixel * restirRows + row] = value; }
float restirWord(Ptr<RestirReconnection> records, uint pixel, uint row, uint word) { return recordView<float>(records)[(pixel * restirRows + row) * 4u + word]; }
void setRestirWord(Ptr<RestirReconnection> records, uint pixel, uint row, uint word, float value) {
    recordView<float>(records)[(pixel * restirRows + row) * 4u + word] = value;
}
//! Sets flags in meta.z.
void addRestirFlags(Ptr<RestirReconnection> records, uint pixel, uint flags) {
    const uint index = (pixel * restirRows + restirRowMeta) * 4u + 2u;
    recordView<uint>(records)[index] = recordView<uint>(records)[index] | flags;
}
