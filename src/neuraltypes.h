#pragma once

namespace neural
{

    using Value  = float;

    // Activation function applied to the weighted sum of a neuron
    enum class EActivationFunction
    {
        Sigmoid,
        Tanh
    };

}