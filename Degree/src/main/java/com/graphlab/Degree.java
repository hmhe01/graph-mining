package com.graphlab;

import org.apache.hadoop.io.IntWritable;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import java.util.*;

import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.mapreduce.lib.input.TextInputFormat;
import org.apache.hadoop.mapreduce.lib.output.TextOutputFormat;
import org.apache.hadoop.fs.Path;
import java.io.IOException;

public class Degree {

    private static int node_count;
    private static HashSet<String> nodes = new HashSet<>();

    public static class Job1Mapper extends Mapper<LongWritable, Text, Text, IntWritable> {
        public void map(LongWritable key, Text value, Mapper.Context context)
                throws IOException, InterruptedException {
            String input = value.toString();
            String[] tokenizedString = input.split( "\t");
            for (String n: tokenizedString){
                nodes.add(n);
                context.write(new Text(n), new IntWritable(1));
            }
        }
    }

    public static class Job1Reducer extends Reducer<Text, IntWritable, Text, IntWritable> {

        public void reduce(Text key, Iterable<IntWritable> values, Context context)
                throws IOException, InterruptedException {
            node_count++;
        }

        @Override
        protected void cleanup(Context context)
                throws IOException, InterruptedException {
            for (String n : nodes){
                context.write(new Text(n), new IntWritable(node_count));
            }
        }
    }

    public static class Job2Mapper extends Mapper<LongWritable, Text, Text, Text>  {

        public void map(LongWritable key, Text text, Mapper.Context context)
                throws IOException, InterruptedException {
            String record = text.toString();
            String[] row_record = record.split("\t");
            context.write(new Text(row_record[0]), new Text(row_record[1]));
        }
    }

    private static HashMap<String, Integer> out_degree = new HashMap<>();

    public static class Job2Reducer extends Reducer<Text, Text, Text, Text> {

        public void reduce(Text key, Iterable<Text> values, Context context){
            int count = 0;

            for (Text n: values){
                count++;
            }
            out_degree.put(key.toString(), count);
        }

        @Override
        protected void cleanup(Context context)
                throws IOException, InterruptedException {
            for (String n : nodes){
                if(out_degree.containsKey(n)){
                    context.write(new Text(n), new Text(out_degree.get(n).toString()));
                }
                else{
                    context.write(new Text(n), new Text("0"));
                }
            }
        }
    }

    private static String input_path;
    private static String output_path;

    public static void main(String[] args) throws
            IOException, ClassNotFoundException, InterruptedException {

        for (int i = 0; i < args.length; ++i) {
            if (args[i].equals("--input_path")) {
                input_path = args[++i];
            } else if (args[i].equals("--outputScheme")) {
                output_path = args[++i];
            }
        }

        Configuration conf = new Configuration();
        conf.set("mapred.textoutputformat.separator", ",");
        conf.set("mapreduce.job.queuename", "default");

        Job OutDegree1 = Job.getInstance(conf, "OutDegree1");

        // required for this to work on flux
        OutDegree1.setJarByClass(Degree.class);

        OutDegree1.setMapperClass(Job1Mapper.class);
        OutDegree1.setReducerClass(Job1Reducer.class);

        OutDegree1.setMapOutputKeyClass(Text.class);
        OutDegree1.setMapOutputValueClass(IntWritable.class);

        OutDegree1.setOutputKeyClass(Text.class);
        OutDegree1.setOutputValueClass(IntWritable.class);

        OutDegree1.setInputFormatClass(TextInputFormat.class);
        OutDegree1.setOutputFormatClass(TextOutputFormat.class);

        FileInputFormat.addInputPath(OutDegree1, new Path(input_path));
        FileOutputFormat.setOutputPath(OutDegree1, new Path(output_path));

        OutDegree1.waitForCompletion(true);

        Job OutDegree2 = Job.getInstance(conf, "OutDegree2");

        // required for this to work on flux
        OutDegree2.setJarByClass(Degree.class);

        OutDegree2.setMapperClass(Job2Mapper.class);
        OutDegree2.setReducerClass(Job2Reducer.class);

        OutDegree2.setMapOutputKeyClass(Text.class);
        OutDegree2.setMapOutputValueClass(Text.class);

        OutDegree2.setOutputKeyClass(Text.class);
        OutDegree2.setOutputValueClass(Text.class);

        OutDegree2.setInputFormatClass(TextInputFormat.class);
        OutDegree2.setOutputFormatClass(TextOutputFormat.class);

        FileInputFormat.addInputPath(OutDegree2, new Path(input_path));
        FileOutputFormat.setOutputPath(OutDegree2, new Path(output_path+"1"));

        OutDegree2.waitForCompletion(true);
    }

}
