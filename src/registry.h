#pragma once

namespace depthify {

struct Model
{
    const char* id;
    const char* menuName;
    const char* menuLabel;
    const char* displayName;
    const char* license;
    const char* source;
};

struct Variant
{
    int model;
    int resolution;
    int resource;
};

const Model* models();
int modelCount();

const Variant* variants();
int variantCount();

// index of the variant for this model nearest the requested resolution, never negative
int selectVariant(int model, int resolution);

}
