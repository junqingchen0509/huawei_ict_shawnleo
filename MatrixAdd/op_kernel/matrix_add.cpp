#include "kernel_operator.h"
#include "matrix_add_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class KernelMatrixAdd {
public:
    __aicore__ inline KernelMatrixAdd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t tileLength)
    {
        this->totalLength = totalLength;
        this->tileLength = tileLength;
        blockIdx = static_cast<uint32_t>(GetBlockIdx());
        blockNum = static_cast<uint32_t>(GetBlockNum());

        xGm.SetGlobalBuffer((__gm__ DTYPE_X *)x, totalLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_Y *)y, totalLength);
        zGm.SetGlobalBuffer((__gm__ DTYPE_Z *)z, totalLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(DTYPE_X));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, tileLength * sizeof(DTYPE_Y));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, tileLength * sizeof(DTYPE_Z));
    }

    __aicore__ inline void Process()
    {
        if (totalLength == 0) {
            return;
        }
        uint32_t tileCount = (totalLength + tileLength - 1) / tileLength;
        for (uint32_t tileIdx = blockIdx; tileIdx < tileCount; tileIdx += blockNum) {
            uint64_t offset = static_cast<uint64_t>(tileIdx) * tileLength;
            uint32_t len = (tileIdx + 1 == tileCount) ?
                (totalLength - static_cast<uint32_t>(offset)) : tileLength;
            CopyIn(offset, len);
            Compute(len);
            CopyOut(offset, len);
        }
    }

private:
    __aicore__ inline void CopyIn(uint64_t offset, uint32_t len)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = inQueueY.AllocTensor<DTYPE_Y>();
        if (len == tileLength) {
            DataCopy(xLocal, xGm[offset], len);
            DataCopy(yLocal, yGm[offset], len);
        } else {
            // Tail tile: copy exact byte length and pad the rest in UB.
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(DTYPE_X)), 0, 0, 0};
            DataCopyPadExtParams<DTYPE_X> padX{false, 0, 0, 0};
            DataCopyPadExtParams<DTYPE_Y> padY{false, 0, 0, 0};
            DataCopyPad(xLocal, xGm[offset], copyParams, padX);
            DataCopyExtParams copyParamsY{1, static_cast<uint32_t>(len * sizeof(DTYPE_Y)), 0, 0, 0};
            DataCopyPad(yLocal, yGm[offset], copyParamsY, padY);
        }
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t len)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = inQueueY.DeQue<DTYPE_Y>();
        LocalTensor<DTYPE_Z> zLocal = outQueueZ.AllocTensor<DTYPE_Z>();

        // Vector instructions operate on 32-byte aligned lengths.
        constexpr uint32_t ALIGN_ELEMENTS = 32 / sizeof(DTYPE_X);
        uint32_t computeLen = (len + ALIGN_ELEMENTS - 1) / ALIGN_ELEMENTS * ALIGN_ELEMENTS;
        Add(zLocal, xLocal, yLocal, computeLen);

        outQueueZ.EnQue<DTYPE_Z>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint64_t offset, uint32_t len)
    {
        LocalTensor<DTYPE_Z> zLocal = outQueueZ.DeQue<DTYPE_Z>();
        if (len == tileLength) {
            DataCopy(zGm[offset], zLocal, len);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(DTYPE_Z)), 0, 0, 0};
            DataCopyPad(zGm[offset], zLocal, copyParams);
        }
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<DTYPE_Y> yGm;
    GlobalTensor<DTYPE_Z> zGm;
    uint32_t totalLength = 0;
    uint32_t tileLength = 0;
    uint32_t blockIdx = 0;
    uint32_t blockNum = 1;
};

extern "C" __global__ __aicore__ void matrix_add(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(MatrixAddTilingData);
    GET_TILING_DATA(tilingData, tiling);
    KernelMatrixAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileLength);
    op.Process();
}
