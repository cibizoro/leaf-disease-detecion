import ai.onnxruntime.*;
import org.opencv.core.*;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;

import java.nio.FloatBuffer;
import java.util.Collections;

public class LeafClassifier {

    private OrtEnvironment env;
    private OrtSession session;
    private int inputWidth = 640;
    private int inputHeight = 640;

    public LeafClassifier(String modelPath) throws Exception {
        env = OrtEnvironment.getEnvironment();
        session = env.createSession(modelPath, new OrtSession.SessionOptions());
    }

    public String predict(String imagePath) throws Exception {
        Mat img = Imgcodecs.imread(imagePath);
        if (img.empty()) {
            throw new Exception("Image not found: " + imagePath);
        }

        // Preprocess image
        Mat resized = new Mat();
        Imgproc.resize(img, resized, new Size(inputWidth, inputHeight));
        Imgproc.cvtColor(resized, resized, Imgproc.COLOR_BGR2RGB);

        // Convert to float array (CHW)
        float[] data = new float[3 * inputWidth * inputHeight];
        int idx = 0;
        for (int c = 0; c < 3; c++) {
            for (int y = 0; y < inputHeight; y++) {
                for (int x = 0; x < inputWidth; x++) {
                    double[] val = resized.get(y, x);
                    data[idx++] = (float) (val[c] / 255.0);
                }
            }
        }

        long[] shape = new long[]{1, 3, inputHeight, inputWidth};
        OnnxTensor inputTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(data), shape);

        // Run inference
        OrtSession.Result results = session.run(Collections.singletonMap("images", inputTensor));

        // Read output safely
        Object resultObj = results.get(0).getValue();
        float[][] output;
        if (resultObj instanceof float[][]) {
            output = (float[][]) resultObj;
        } else if (resultObj instanceof float[][][]) {
            float[][][] temp = (float[][][]) resultObj;
            output = temp[0]; // take first batch
        } else {
            throw new Exception("Unexpected output type: " + resultObj.getClass());
        }

        // Assume output[0][0] = probability Healthy, output[0][1] = probability Diseased
        float healthyProb = output[0][0];
        float diseasedProb = output[0][1];

        return diseasedProb > healthyProb ? "Diseased" : "Healthy";
    }
}
