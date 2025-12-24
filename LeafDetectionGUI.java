// LeafDetectionGUI.java
import javax.swing.*;
import java.awt.event.*;
import java.io.File;
import org.opencv.core.Core;

public class LeafDetectionGUI {

    public static void main(String[] args) {
        // Load OpenCV native library
        System.loadLibrary(Core.NATIVE_LIBRARY_NAME);

        // Load ONNX Runtime native library (from -Djava.library.path)
        System.loadLibrary("onnxruntime");

        SwingUtilities.invokeLater(() -> {
            JFrame frame = new JFrame("Leaf Disease Prediction");
            frame.setSize(400, 200);
            frame.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);

            JButton uploadBtn = new JButton("Upload Leaf Image");
            JLabel resultLabel = new JLabel("Result: ");

            frame.getContentPane().add(uploadBtn, "North");
            frame.getContentPane().add(resultLabel, "Center");

            uploadBtn.addActionListener(e -> {
                JFileChooser chooser = new JFileChooser();
                int res = chooser.showOpenDialog(frame);
                if (res == JFileChooser.APPROVE_OPTION) {
                    File file = chooser.getSelectedFile();
                    try {
                        LeafClassifier classifier = new LeafClassifier(
                            "C:\\Users\\CIBI ARULNATH\\cibik\\cibik\\models\\leaf.onnx"
                        );

                        String prediction = classifier.predict(file.getAbsolutePath());
                        resultLabel.setText("Result: " + prediction);

                    } catch (Exception ex) {
                        ex.printStackTrace();
                        resultLabel.setText("Error: " + ex.getMessage());
                    }
                }
            });

            frame.setVisible(true);
        });
    }
}
