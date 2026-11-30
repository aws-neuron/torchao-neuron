#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# Modifications Copyright (c) Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.


# terminate script on first error
set -e

# Run on CUDA or on a Neuron trn3 device.
if python -c 'from torchao.testing.utils import mx_device_available
print(mx_device_available())' | grep -q "False"; then
    echo "Skipping: no CUDA or Neuron device available."
    exit
fi

# integration tests for TP/SP
torchrun --nproc_per_node 2 test/prototype/mx_formats/test_mxfp8_allgather.py