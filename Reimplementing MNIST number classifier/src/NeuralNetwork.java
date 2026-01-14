import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.awt.image.Raster;
import java.io.File;
import java.io.IOException;
import java.math.*;
import java.util.Random;


public class NeuralNetwork {

    int hidden_layers;
    Neuron neurons[][];
    double neuron_derivatives[][];

    public NeuralNetwork(int hidden_layers, int layer_width) {
        this.hidden_layers = hidden_layers;
        neurons = new Neuron[hidden_layers + 2][];
        neuron_derivatives = new double[hidden_layers + 2][];
        neurons[0] = new Neuron[28 * 28];
        neuron_derivatives[0] = new double[28 * 28];
        for (int i = 0; i < 28 * 28; i++)
        {
            neurons[0][i] = new Neuron(0,  0);
            neuron_derivatives[0][i] = 0;
        }
        for(int i = 1; i < hidden_layers + 1; i++)
        {
            neurons[i] = new Neuron[layer_width];
            neuron_derivatives[i] = new double[layer_width];
            for(int j = 0; j < layer_width; j++)
            {
                neurons[i][j] = new Neuron(0, neurons[i - 1].length);
            }
        }
        neurons[hidden_layers + 1] = new Neuron[10];
        neuron_derivatives[hidden_layers + 1] = new double[10];
        for(int i = 0; i < 10; i++)
        {
            neurons[hidden_layers + 1][i] = new Neuron(0, neurons[hidden_layers].length);
            neuron_derivatives[hidden_layers + 1][i] = 0;
        }

    }

    public double calculate_loss(int answer[])
    {
        double loss = 0;
        for(int i = 0; i < 10; i++)
        {
            loss += Math.pow(neurons[hidden_layers + 1][i].value - (double)answer[i], 2);
        }
        loss = Math.sqrt(loss);
        return loss;
    }

    public int check_result()
    {
        int result = -1;
        double max_value = -1;
        for(int i = 0; i < 10; i++)
        {
            if(neurons[hidden_layers + 1][i].value >= max_value) {result = i; max_value = neurons[hidden_layers + 1][i].value;}
        }
        return result;
    }

    public void calculate_weights(int layer, double delta)
    {
        if(layer == 0) {return;}
        for(int neuron_number = 0; neuron_number < neurons[layer].length; neuron_number++)
        {
            for(int weight_number = 0; weight_number < neurons[layer][neuron_number].weights.length; weight_number++)
            {
                //double weight_change = neurons[layer - 1][weight_number].value * neuron_derivatives[layer];
            }
        }
    }

    public void train_network(double delta, int[] answer)
    {
        for(int i = hidden_layers + 2; i > 0; i--)
        {
            train_layer(i, delta, answer);
        }
    }


    public void train_layer(int layer, double delta, int[] answer)
    {
        if(layer == hidden_layers + 2)
        {
            for(int neuron_number = 0; neuron_number < neurons[layer - 1].length; neuron_number++)
            {
                double a = 0;
                double b = answer[neuron_number];
                for(int i = 0; i < 10; i++) {
                    if (i == neuron_number) {
                        continue;
                    }
                    a += Math.pow(neurons[layer - 1][i].value - answer[i], 2);
                }
                double derivative_top = 2 * (neurons[layer - 1][neuron_number].value - answer[neuron_number]);
                double derivative_bottom = 2 * Math.sqrt(a + Math.pow(neurons[layer - 1][neuron_number].value - b, 2 ));
                double derivative = derivative_top / derivative_bottom;
                neuron_derivatives[layer - 1][neuron_number] = -1 * derivative;
            }
            return;
        }
        double weighted_sums[] = new double[neurons[layer].length];
        double sub_results[][] = new double[neurons[layer].length][neurons[layer - 1].length];
        for(int i = 0; i < neurons[layer].length; i++) {
            weighted_sums[i] = 0;
            for (int j = 0; j < neurons[layer - 1].length; j++) {
                weighted_sums[i] += neurons[layer - 1][j].value * neurons[layer][i].weights[j];
            }
        }
        for(int neuron_number = 0; neuron_number < neurons[layer].length; neuron_number++)
        {
            for(int weight_number = 0; weight_number < neurons[layer - 1].length; weight_number++)
            {
                sub_results[neuron_number][weight_number] = Math.exp(- weighted_sums[neuron_number]) /
                        Math.pow(1 + Math.exp(-weighted_sums[neuron_number]), 2);
                sub_results[neuron_number][weight_number] *= neuron_derivatives[layer][neuron_number];
            }
        }
        for(int neuron_number = 0; neuron_number < neurons[layer - 1].length; neuron_number++)
        {
            if(layer == 1) {break;}
            neuron_derivatives[layer - 1][neuron_number] = 0;
            for(int i = 0; i < sub_results.length; i++)
            {
                neuron_derivatives[layer - 1][neuron_number] += sub_results[i][neuron_number] * neurons[layer][i].weights[neuron_number];
            }
        }
        for(int neuron_number = 0; neuron_number < neurons[layer].length; neuron_number++)
        {
            for(int weight_number = 0; weight_number < neurons[layer][neuron_number].weights.length; weight_number++)
            {
                double weight_change = 0;
                weight_change = sub_results[neuron_number][weight_number] * neurons[layer - 1][weight_number].value * delta;
                neurons[layer][neuron_number].weights[weight_number] += weight_change;
            }
        }
    }



    public void load_image(String path) throws IOException {
        BufferedImage image = ImageIO.read(new File(path));
        Raster raster = image.getData();
        int data_i[] = new int[28 * 28];
        //System.out.println(raster.getWidth() + " " + raster.getHeight());
        raster.getPixels(0, 0, raster.getWidth(), raster.getHeight(), data_i);
        //System.out.println(data);
        double data[] = new double[28 * 28];
        for (int i = 0;i < data.length; i++)
        {
            data[i] = (double)data_i[i] / 256.0f;
        }
         for(int i = 0; i < 28 * 28; i++)
        {
            neurons[0][i].value = data[i];
        }
    }

public void process_image(String path) throws IOException {
    //System.out.println(path);
        load_image(path);
        for(int i = 1; i < hidden_layers + 2; i++)
        {
            for(int j = 0; j < neurons[i].length; j++)
            {
                activate_neuron(i, j);
            }
        }
    }

    public void activate_neuron(int layer, int neuron_number)
    {
        double weighted_sum = 0;
        for(int i = 0; i < neurons[layer][neuron_number].weights.length; i++)
        {
            weighted_sum += neurons[layer - 1][i].value * neurons[layer][neuron_number].weights[i];
        }
        neurons[layer][neuron_number].value = sigmoid_function(weighted_sum);
    }

    public double sigmoid_function(double value)
    {
        if(value >= 200) {return 200;}
        if(value <= -200) {return -200;}
        double activated_value = 1 / (1 + Math.exp(-value));
        return activated_value;
    }

    public void print_output()
    {
        for(int i = 0; i < 10; i++)
        {
            System.out.println(i + ":   " + neurons[hidden_layers + 1][i].value);
        }
        int number = 0;
        double max = neurons[hidden_layers + 1][0].value;
        for(int i = 1; i < 10; i++)
        {
            if(neurons[hidden_layers + 1][i].value > max)
            {
                max = neurons[hidden_layers + 1][i].value;
                number = i;
            }
        }
        System.out.println("It's " + number + "!");

    }




}