using Microsoft.ML.OnnxRuntime;
using RapidOCRSharpOnnx.Configurations;
using RapidOCRSharpOnnx.Inference;
using RapidOCRSharpOnnx.Inference.PPOCR_Cls;
using RapidOCRSharpOnnx.Inference.PPOCR_Det;
using RapidOCRSharpOnnx.Inference.PPOCR_Rec;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;


// Author: Hongtao Luo
// Date: 12/29/2026 9:39:02 AM

namespace RapidOCRSharpOnnx.Providers
{
    public class ExecutionProviderWindowsML : ExecutionProvider
    {
        public ExecutionProviderWindowsML(OcrConfig ocrConfig, SessionOptions detOpt, SessionOptions clsOpt, SessionOptions recOpt)
           : base(ocrConfig, detOpt, clsOpt, recOpt)
        {

        }

        protected override InferenceSession BuildInferenceSession(string modelPath, SessionOptions sessionOptions)
        {
            using SessionOptions opt = BuildSessionOptionsBase(sessionOptions);
            return new InferenceSession(modelPath, opt);
        }

        protected override IOcrClassifier CreateOcrClassifier(InferenceSession session, IClsPostprocess postprocess, IClsPreprocess preprocess)
        {
            return new TextClassifierOrtVal(session, postprocess, preprocess, OcrConfig, GetDeviceType());
        }

        protected override IOcrDetector CreateOcrDetector(InferenceSession session, IDetPostprocess postprocess, IDetPreprocess preprocess)
        {
            return new TextDetectorOrtVal(session, postprocess, preprocess, OcrConfig, GetDeviceType());
        }

        protected override IOcrRecognizer CreateOcrRecognizer(InferenceSession session, IRecPostprocess postprocess, IRecPreprocess preprocess)
        {
            return new TextRecognizerOrtVal(session, postprocess, preprocess, OcrConfig, GetDeviceType());
        }

        protected override DeviceType GetDeviceType()
        {
            return DeviceType.CPU;
        }
    }
}
