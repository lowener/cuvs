/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../ann_cagra_osq.cuh"

#include <gtest/gtest.h>

namespace cuvs::neighbors::cagra {

TEST_P(AnnCagraOsqTest, AnnCagraOsqSearchRecall) { this->testSearchRecall(); }
TEST_P(AnnCagraOsqTest, AnnCagraOsqGraphShape) { this->testGraphShape(); }
TEST_P(AnnCagraOsqTest, AnnCagraOsqGraphOnlyBuild) { this->testGraphOnlyBuild(); }
TEST_P(AnnCagraOsqTest, AnnCagraOsqSerializeRoundTrip) { this->testSerializeRoundTrip(); }
TEST_P(AnnCagraOsqTest, AnnCagraOsqUnsupportedParams) { this->testUnsupportedParams(); }

INSTANTIATE_TEST_CASE_P(AnnCagraOsqTest, AnnCagraOsqTest, ::testing::ValuesIn(osq_inputs));

}  // namespace cuvs::neighbors::cagra
