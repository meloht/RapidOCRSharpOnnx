using Microsoft.ML.OnnxRuntime;
using Microsoft.VisualBasic;
using Microsoft.Windows.AI.MachineLearning;
using RapidOCRSharpOnnx.Configurations;
using RapidOCRSharpOnnx.Providers;
using RapidOCRSharpOnnx.Utils;
using System.Diagnostics;

namespace RapidOCRSharpOnnx.ConsoleWindowsML
{
    internal class Program
    {
        static void Main(string[] args)
        {
            Console.WriteLine("Hello, World!");
            Task task = Task.Run(async () => { await TestListSeqAsync(); });
            Task.WaitAll(task);
        }

        private static async Task TestListSeqAsync()
        {
            string detectPath = @"D:\code\RapidOCRSharpOnnx\RapidOCRSharpOnnx.TestCommon\Models\ch_PP-OCRv5_det_mobile.onnx";
            string recogPath = @"D:\code\RapidOCRSharpOnnx\RapidOCRSharpOnnx.TestCommon\Models\ch_PP-OCRv5_rec_mobile.onnx";
            string clsPath = @"D:\code\RapidOCRSharpOnnx\RapidOCRSharpOnnx.TestCommon\Models\ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx";
            string saveDir = @"D:\code\model\OCRTestImagesResults";

            using var options = new SessionOptions();

            options.SetEpSelectionPolicy(ExecutionProviderDevicePolicy.MAX_PERFORMANCE);
            var catalog = ExecutionProviderCatalog.GetDefault();
            await catalog.EnsureAndRegisterCertifiedAsync();
   
            // string saveDir = null;
            using RapidOCRSharp ocr = new RapidOCRSharp(new ExecutionProviderWindowsML(new OcrConfig(detectPath, recogPath, LangRec.CH, OCRVersion.PPOCRV5, clsPath), options, options, options));
            var list = Directory.GetFiles(@"D:\code\model\OCRTestImages");
            Stopwatch sw = new Stopwatch();
            sw.Start();

            foreach (var item in list)
            {
                string resPath = Path.Combine(saveDir, $"res_{Path.GetFileName(item)}");
                var res = ocr.RecognizeText(item, resPath);
                Console.WriteLine(res);
            }

            sw.Stop();
            Console.WriteLine($"BatchAsync Time: {sw.ElapsedMilliseconds} ms");


            Console.WriteLine("end");
        }
    }
}
