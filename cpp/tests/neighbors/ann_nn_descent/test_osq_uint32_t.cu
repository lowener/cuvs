/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../ann_nn_descent_osq.cuh"

#include <gtest/gtest.h>

namespace cuvs::neighbors::nn_descent {
TEST_P(AnnNNDescentOsqTest, AnnNNDescentOsq) { this->testNNDescent(); }

INSTANTIATE_TEST_CASE_P(AnnNNDescentOsqTest, AnnNNDescentOsqTest, ::testing::ValuesIn(osq_inputs));
}  // namespace cuvs::neighbors::nn_descent
