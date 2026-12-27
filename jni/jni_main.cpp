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

JNIEXPORT jlongArray JNICALL
Java_com_cpu_seamlessloopmobile_jni_NativeAudio_findLoopPoints(
    JNIEnv* env, jobject /*thiz*/, jfloatArray pcm, jint sampleRate, jint channels, jint topN)
{
    if (!pcm || sampleRate <= 0 || channels <= 0) {
        jclass exClass = env->FindClass("java/lang/IllegalArgumentException");
        if (exClass) env->ThrowNew(exClass, "invalid pcm, sampleRate, or channels");
        return nullptr;
    }

    jsize totalFloats = env->GetArrayLength(pcm);
    if (totalFloats < 0 || (totalFloats % channels) != 0) {
        jclass exClass = env->FindClass("java/lang/IllegalArgumentException");
        if (exClass) env->ThrowNew(exClass, "pcm length must be a multiple of channels");
        return nullptr;
    }
    int64_t numFrames = static_cast<int64_t>(totalFloats) / static_cast<int64_t>(channels);
    if (numFrames <= 0) {
        return env->NewLongArray(0);
    }

    jfloat* pcmPtr = env->GetFloatArrayElements(pcm, nullptr);
    if (!pcmPtr) return nullptr;

    int capacity = std::max(1, static_cast<int>(topN));
    std::vector<lf_loop_point_t> points(static_cast<size_t>(capacity));

    int count = lf_analyze_pcm(
        pcmPtr, numFrames,
        static_cast<int>(sampleRate),
        static_cast<int>(channels),
        capacity, points.data(), capacity);

    env->ReleaseFloatArrayElements(pcm, pcmPtr, JNI_ABORT);

    if (count < 0) {
        const char* err = lf_get_last_error();
        jclass exClass = env->FindClass("java/lang/RuntimeException");
        if (exClass) env->ThrowNew(exClass, (err && err[0]) ? err : "loop analysis failed");
        return nullptr;
    }

    jlongArray result = env->NewLongArray(count * 2);
    if (!result) return nullptr;

    if (count > 0) {
        std::vector<jlong> flat(static_cast<size_t>(count) * 2);
        for (int i = 0; i < count; ++i) {
            flat[static_cast<size_t>(i) * 2]     = static_cast<jlong>(points[static_cast<size_t>(i)].loopStart);
            flat[static_cast<size_t>(i) * 2 + 1] = static_cast<jlong>(points[static_cast<size_t>(i)].loopEnd);
        }
        env->SetLongArrayRegion(result, 0, count * 2, flat.data());
    }

    return result;
}

} // extern "C"
