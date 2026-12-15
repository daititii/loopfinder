#include <jni.h>
#include <algorithm>
#include <string>
#include <vector>

#include "loopfinder/loopfinder_api.h"

extern "C" {

JNIEXPORT jobjectArray JNICALL
Java_com_cpu_seamlessloopmobile_jni_NativeAudio_analyzeLoopPoints(
    JNIEnv* env, jclass /*clazz*/, jstring filePath, jint topN)
{
    if (!filePath) {
        jclass exClass = env->FindClass("java/lang/IllegalArgumentException");
        if (exClass) env->ThrowNew(exClass, "filePath is null");
        return nullptr;
    }

    const char* pathCStr = env->GetStringUTFChars(filePath, nullptr);
    if (!pathCStr) return nullptr;
    std::string path(pathCStr);
    env->ReleaseStringUTFChars(filePath, pathCStr);

    int capacity = std::max(1, static_cast<int>(topN));
    std::vector<lf_loop_point_t> points(static_cast<size_t>(capacity));

    int count = lf_analyze_file(path.c_str(), capacity, points.data(), capacity);
    if (count < 0) {
        const char* err = lf_get_last_error();
        jclass exClass = env->FindClass("java/lang/RuntimeException");
        if (exClass) env->ThrowNew(exClass, (err && err[0]) ? err : "loop analysis failed");
        return nullptr;
    }

    jclass loopPointClass = env->FindClass("com/cpu/seamlessloopmobile/jni/LoopPoint");
    if (!loopPointClass) return nullptr;

    jmethodID constructor = env->GetMethodID(loopPointClass, "<init>", "(JJFFF)V");
    if (!constructor) return nullptr;

    jobjectArray result = env->NewObjectArray(count, loopPointClass, nullptr);
    if (!result) return nullptr;

    for (int i = 0; i < count; ++i) {
        jobject lpObj = env->NewObject(
            loopPointClass, constructor,
            static_cast<jlong>(points[static_cast<size_t>(i)].loopStart),
            static_cast<jlong>(points[static_cast<size_t>(i)].loopEnd),
            static_cast<jfloat>(points[static_cast<size_t>(i)].noteDiff),
            static_cast<jfloat>(points[static_cast<size_t>(i)].loudnessDiff),
            static_cast<jfloat>(points[static_cast<size_t>(i)].score));
        if (!lpObj) return nullptr;
        env->SetObjectArrayElement(result, i, lpObj);
        env->DeleteLocalRef(lpObj);
    }

    return result;
}

} // extern "C"
