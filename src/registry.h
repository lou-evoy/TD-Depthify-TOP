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
    int resource;
    int resolution;
};

const Model* models();
int modelCount();

}
