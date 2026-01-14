import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.awt.image.Raster;
import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.util.Random;
import java.util.Random.*;
import java.util.Scanner;

public class Main {
    public static void main(String[] args) throws IOException {
        File Images[][] = new File[10][];
        String filePaths[][] = new String[10][];
        for(int i = 0; i < 10; i++)
        {
            File dir = new File("./Dataset/train/" + i);
            File[] tmp = dir.listFiles();
            Images[i] = tmp;
            String tmp_string[] = new String[tmp.length];
            for(int j = 0; j < tmp.length; j++)
            {
                String path = "./Dataset/train/" + i + "/" + tmp[j].getName();
                //System.out.println(path);
                tmp_string[j] = path;
            }
            filePaths[i] = tmp_string;
        }




        double data[] = read_image("./Dataset/train/0/1.png");
        //System.out.println("Cringe");


        NeuralNetwork neural_netwok = new NeuralNetwork(5, 50) ;
        neural_netwok.load_image("./Dataset/train/0/1.png");
        neural_netwok.process_image("./Dataset/train/0/1.png");
        //neural_netwok.print_output();
        int answer[] = {1, 0, 0, 0, 0, 0, 0, 0, 0, 0};

/*
        for(int i = 0; i < 400; i ++)
        {
            neural_netwok.process_image("./Dataset/train/3/10.png");
            neural_netwok.train_network(0.2, generate_answer(3));
            neural_netwok.process_image("./Dataset/train/7/101.png");
            neural_netwok.train_network(0.2, generate_answer(7));
            neural_netwok.print_output();
        }
        neural_netwok.process_image("./Dataset/train/3/10.png");
        neural_netwok.print_output();
        neural_netwok.process_image("./Dataset/train/7/101.png");
        neural_netwok.print_output();


 */
        for(int i = 0; i < 100; i++) {
            System.out.println("Number of training cycle:   " + i);
            batch_train(10, 1, 10, 0.1, neural_netwok, filePaths);
            validate(50, neural_netwok, filePaths);
        }

        while(true)
        {
            Scanner scanner = new Scanner(System.in);
            String input = scanner.nextLine();
            input = "./Dataset/test/" + input + ".png";
            neural_netwok.process_image(input);
            neural_netwok.print_output();
        }


    }
    public static void validate(int images, NeuralNetwork neuralNetwork, String filepaths[][])  {
        double loss_by_numbers[] = new double[10];
        double accuracy_by_numbers[] = new double[10];
        double accuracy = 0;
        double loss = 0;
        for(int i = 0; i < 10; i++) {
            loss_by_numbers[i] = 0;
            accuracy_by_numbers[i] = 0;
            Random random = new Random();
            int offset = Math.abs(random.nextInt()) % 5000;
            int answer[] = generate_answer(i);
            for (int k = offset; k < offset + images; k++) {
                try {
                    neuralNetwork.process_image(filepaths[i][k]);
                } catch (IOException e) {
                    System.out.println("Wrong file name");
                }
                loss_by_numbers[i] += neuralNetwork.calculate_loss(answer);
                if (neuralNetwork.check_result() == i) {
                    accuracy_by_numbers[i] += 1;
                }
            }
        }
        for(int j = 0; j < 10; j++)
        {
            accuracy_by_numbers[j] = accuracy_by_numbers[j] / images;
            loss_by_numbers[j] = loss_by_numbers[j] / images;
            accuracy += accuracy_by_numbers[j];
            loss += loss_by_numbers[j];
        }
        accuracy = accuracy / 10 * 100;
        loss = loss / 10;
        System.out.println("Accuracy by numbers: ");
        for(int j = 0; j < 10; j++)
        {
            System.out.println(j + ":   " + accuracy_by_numbers[j] * 100 + "%");
        }
        System.out.println("");
        System.out.println("Error by numbers: ");
        for (int j = 0; j < 10; j++)
        {
            System.out.println(j + ":   " + loss_by_numbers[j]);
        }
        System.out.println("");
        System.out.println("Total accuracy:   " + accuracy + "%");
        System.out.println("Total error:   " + loss);
        System.out.println("");
    }

    public static void batch_train(int images, int image_repetitions, int global_repetitions, double delta, NeuralNetwork neura_network, String filenames[][]) throws IOException {
        for(int i = 0; i < global_repetitions; i++)
        {
            //System.out.println("Глобальная тренировка номер: " + i);
            for(int j = 0; j < 10; j++) {
                Random random = new Random();
                int offset = Math.abs(random.nextInt()) % 5000;
                int answer[] = generate_answer(j);
                for (int k = offset; k < offset + images; k++)
                {
                    for(int n = 0; n < image_repetitions; n++)
                    {
                        //System.out.println(j + " " + k);
                        neura_network.process_image(filenames[j][k]);
                        neura_network.train_network(delta, answer);
                    }
                }
            }
        }
    }

    public static int[] generate_answer(int answer)
    {
        int result[] = new int[10];
        for(int i  = 0; i < 10; i++)
        {
            if(i == answer) {result[i] = 1;}
            else {result[i] = 0;}
        }
        return result;
    }

    public static double[] read_image(String path) throws IOException {
        BufferedImage image = ImageIO.read(new File(path));
        Raster raster = image.getData();
        int data_i[] = new int[28 * 28];
        raster.getPixels(0, 0, raster.getWidth(), raster.getHeight(), data_i);
        //System.out.println(data);
        double data[] = new double[28 * 28];
        for (int i = 0;i < data.length; i++)
        {
            data[i] = (double)data_i[i] / 256.0f;
        }
        return data;
    }

    public static void print_image(String path) throws IOException {
        BufferedImage image = ImageIO.read(new File(path));
        Raster raster = image.getData();
        int data_i[] = new int[28 * 28];
        raster.getPixels(0, 0, raster.getWidth(), raster.getHeight(), data_i);
        //System.out.println(data);
        for(int i = 0; i < 28; i++)
        {
            for(int j = 0; j < 28; j++)
            {
                System.out.print((data_i[i * 28 + j]) + " ");
            }
            System.out.println("");
        }
    }
}