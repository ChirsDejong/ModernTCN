/* Desktop verifier: 225 little-endian float32 values in, two risks out. */
#include <stdio.h>
#include <string.h>
#include "include/c_api/model_c.h"

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s MODEL.ms INPUT.bin RISKS.bin\n", argv[0]);
        return 1;
    }
    MSContextHandle context = MSContextCreate();
    if (!context) return 2;
    MSContextSetThreadNum(context, 1);
    MSContextAddDeviceInfo(context, MSDeviceInfoCreate(kMSDeviceTypeCPU));
    MSModelHandle model = MSModelCreate();
    if (MSModelBuildFromFile(model, argv[1], kMSModelTypeMindIR, context) != kMSStatusSuccess)
        return 2;
    MSTensorHandleArray inputs = MSModelGetInputs(model);
    MSTensorHandleArray outputs = MSModelGetOutputs(model);
    if (inputs.handle_num != 1 || outputs.handle_num != 1)
        return 3;
    MSTensorHandle input = inputs.handle_list[0], output = outputs.handle_list[0];
    float history[225];
    if (MSTensorGetDataType(input) != kMSDataTypeNumberTypeFloat32 ||
        MSTensorGetDataType(output) != kMSDataTypeNumberTypeFloat32 ||
        MSTensorGetDataSize(input) != sizeof(history) || MSTensorGetDataSize(output) != 2 * sizeof(float))
        return 4;
    fprintf(stderr, "input=%s output=%s\n", MSTensorGetName(input), MSTensorGetName(output));
    FILE *src = fopen(argv[2], "rb"), *dst = fopen(argv[3], "wb");
    if (!src || !dst)
        return 5;
    size_t bytes;
    while ((bytes = fread(history, 1, sizeof(history), src)) > 0) {
        if (bytes != sizeof(history))
            return 6;
        memcpy(MSTensorGetMutableData(input), history, sizeof(history));
        if (MSModelPredict(model, inputs, &outputs, NULL, NULL) != kMSStatusSuccess)
            return 7;
        if (fwrite(MSTensorGetData(outputs.handle_list[0]), sizeof(float), 2, dst) != 2)
            return 8;
    }
    if (ferror(src) || fclose(src) || fclose(dst))
        return 9;
    MSModelDestroy(&model);
    return 0;
}
