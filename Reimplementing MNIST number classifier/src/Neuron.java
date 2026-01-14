import java.util.Random;


public class Neuron {
    double value;
    double weights[];
    public Neuron(float value, int weigths_number) {
        this.value = value;
        this.weights = new double[weigths_number];
        Random r = new Random();
        for (int i = 0; i < weigths_number; i++)
        {
            weights[i] = -1 + 2 * r.nextDouble();
        }
    }
}