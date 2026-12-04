// Device-selection probe for the MACA mc runtime.
//
// With an argument N: call mcSetDevice(N), then read mcGetDevice().
// Without an argument: do not call mcSetDevice; only read mcGetDevice(), so
// CUDA-style visibility variables can be tested in isolation.

#include <mc_runtime.h>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
  if (argc > 1) {
    const int target = std::atoi(argv[1]);
    if (mcSetDevice(target) != mcSuccess) {
      std::printf("mcSetDevice(%d)=error\n", target);
      return 1;
    }
    std::printf("mcSetDevice(%d)=ok ", target);
  } else {
    std::printf("no_set ");
  }
  int device = -1;
  const mcError_t error = mcGetDevice(&device);
  if (error != mcSuccess) {
    std::printf("mcGetDevice=error(%d)\n", static_cast<int>(error));
    return 1;
  }
  mcDeviceProp_t properties{};
  if (mcGetDeviceProperties(&properties, device) == mcSuccess) {
    std::printf("mcGetDevice=%d name=%s pciBusID=0x%02x mp=%d\n", device,
                properties.name, properties.pciBusID,
                properties.multiProcessorCount);
  } else {
    std::printf("mcGetDevice=%d properties=error\n", device);
  }
  return 0;
}
